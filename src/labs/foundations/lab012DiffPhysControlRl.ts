import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type BurgersControlEvalResult,
  evaluatePpoVsDpControl
} from "../../sim/pbdlFoundations";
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

export interface Lab012Sim {
  inspectStep: number;
  res: BurgersControlEvalResult;
  lastKey: string;
}

function ensureSim012(sim: Lab012Sim, params: LabParams): void {
  const ew = clamp(Number(params.effortWeight ?? 0.001), 0.0004, 0.25);
  const subgoalLevels = Math.round(clamp(Number(params.subgoalLevels ?? 2), 1, 4));
  const chaosGain = clamp(Number(params.chaosGain ?? 1.0), 0.6, 2.8);
  const ppoBudget = Math.round(clamp(Number(params.ppoBudget ?? 96), 48, 456));
  const key = `${ew.toFixed(3)}|${subgoalLevels}|${chaosGain.toFixed(2)}|${ppoBudget}`;
  if (key !== sim.lastKey) {
    sim.res = evaluatePpoVsDpControl({ effortWeight: ew, subgoalLevels, chaosGain, ppoBudget });
    sim.lastKey = key;
  }
}

const Lab012Inspector: React.FC<LabInspectorProps<Lab012Sim>> = ({ sim, params }) => {
  ensureSim012(sim, params);
  const r = sim.res;
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Terminal Error ||u_T − u*||² / 2"),
      React.createElement("div", null, `DP Direct Adjoint: ${r.dpTerminalErr.toFixed(4)}`),
      React.createElement("div", null, `Hierarchical OP+CFE: ${r.opTerminalErr.toFixed(4)}`),
      React.createElement("div", null, `PPO-clip RL: ${r.ppoTerminalErr.toFixed(4)}`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Control Energy Cost"),
      React.createElement("div", null, `DP Effort: ${r.dpEffort.toFixed(4)}`),
      React.createElement("div", null, `OP+CFE Effort: ${r.opEffort.toFixed(4)}`),
      React.createElement("div", null, `PPO Effort: ${r.ppoEffort.toFixed(4)}`)
    )
  );
};

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return { x: box.x, y: box.y, w: box.w, h: box.h, cx: box.x + box.w * 0.5, cy: box.y + box.h * 0.5, fullW: root.fullW, fullH: root.fullH };
}

function drawWaveformPanel(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  res: BurgersControlEvalResult,
  showMethod: string,
  inspectStep: number,
  stage: string
) {
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    `1D Burgers Optimal Control (t = ${inspectStep} / ${res.tSteps})`,
    `N = ${res.n} cells`,
    PALETTE.blue
  );
  const narrow = inner.w < 350;
  const isSetup = stage === "setup";
  const legendPills: { text: string; color?: string; border?: string }[] = [
    ...(isSetup ? [{ text: "Start u₀", color: PALETTE.sub, border: "#cbd5e1" }] : []),
    { text: "Target u*", color: PALETTE.ink, border: "#cbd5e1" }
  ];
  if (!isSetup) {
    if (showMethod === "op") {
      legendPills.push(
        { text: "Sub-goals", color: PALETTE.purple, border: `${PALETTE.purple}44` },
        { text: "OP+CFE", color: PALETTE.purple, border: `${PALETTE.purple}77` }
      );
    }
    if (showMethod === "both" || showMethod === "dp") {
      legendPills.push({ text: "DP", color: PALETTE.green, border: `${PALETTE.green}66` });
    }
    if (showMethod === "both" || showMethod === "ppo") {
      legendPills.push({ text: "PPO", color: PALETTE.orange, border: `${PALETTE.orange}66` });
    }
  }

  const padL = narrow ? 30 : 36;
  const padR = 10;
  const padT = narrow && legendPills.length >= 3 ? 34 : 22;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const yMin = -0.6;
  const yMax = 1.15;
  const toX = (x: number) => px0 + ((x + 1) * 0.5) * pw;
  const toY = (u: number) => py0 + ((yMax - u) / (yMax - yMin)) * ph;

  ctx.strokeStyle = PALETTE.line;
  ctx.beginPath();
  ctx.moveTo(px0, toY(0));
  ctx.lineTo(px0 + pw, toY(0));
  ctx.stroke();
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  // Ghost initial condition & sub-goals
  const plot = (arr: number[], color: string, dash?: number[], w = 2.2) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(px0, py0, pw, ph);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(toX(res.xGrid[i]), toY(v)) : ctx.lineTo(toX(res.xGrid[i]), toY(v))));
    ctx.stroke();
    ctx.restore();
  };

  plot(res.u0, "#cbd5e1", [3, 3], 1.6);
  if (!isSetup && showMethod === "op") {
    for (const sg of res.subgoalFrames) {
      plot(sg, "rgba(98,80,214,0.35)", [4, 4], 1.3);
    }
  }
  plot(res.uTarget, PALETTE.ink, [6, 4], 2.0);
  const stIdx = clamp(inspectStep, 0, res.tSteps);
  if (!isSetup) {
    if (showMethod === "both" || showMethod === "ppo") {
      plot(res.ppoTraj[Math.min(stIdx, res.ppoTraj.length - 1)], PALETTE.orange, undefined, 2.2);
    }
    if (showMethod === "both" || showMethod === "dp") {
      plot(res.dpTraj[Math.min(stIdx, res.dpTraj.length - 1)], PALETTE.green, undefined, 2.5);
    }
    if (showMethod === "op") {
      plot(res.opTraj[Math.min(stIdx, res.opTraj.length - 1)], PALETTE.purple, undefined, 2.5);
    }
  }

  drawPillRow(ctx, legendPills, inner.x, inner.y + 2, inner.w, {
    align: "center",
    font: narrow
      ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
      : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
    gapX: 4,
    rowH: 16,
    padX: 5,
    padY: 1.5
  });

  ctx.fillStyle = PALETTE.sub;
  ctx.font = narrow ? "600 8.8px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("x = −1", px0 + 18, py0 + ph + 14);
  ctx.fillText(narrow ? "domain x" : "domain x (pinned 0 at walls)", px0 + pw * 0.5, py0 + ph + 14);
  ctx.fillText("x = +1", px0 + pw - 18, py0 + ph + 14);
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const waveTicks = ph >= 64 ? [1.0, 0, -0.5] : [1.0, 0];
  for (const wt of waveTicks) {
    ctx.fillText(wt === 0 ? "0" : wt.toFixed(1), px0 - 4, clamp(toY(wt), py0 + 5, py0 + ph - 3));
  }
}

function drawConvergenceOrGradPanel(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  res: BurgersControlEvalResult,
  stage: string,
  showMethod: string,
  ppoBudget: number
) {
  if (stage === "grad") {
    const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Backward Gradient Norm ||∂J/∂a_t||", "Raw BPTT vs. SBPTT (log₁₀)", PALETTE.red);
    const narrow = inner.w < 340;
    const padL = narrow ? 32 : 40;
    const padR = 12;
    const padT = 22;
    const padB = 24;
    const pw = Math.max(40, inner.w - padL - padR);
    const ph = Math.max(40, inner.h - padT - padB);
    const px0 = inner.x + padL;
    const py0 = inner.y + padT;
    const minLog = -3;
    const maxLog = 3;
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(px0, py0, pw, ph);
    const plot = (arr: number[], color: string, dash?: number[]) => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(px0, py0, pw, ph);
      ctx.clip();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.3;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      arr.forEach((v, t) => {
        const px = px0 + (t / Math.max(1, arr.length - 1)) * pw;
        const lv = Math.log10(Math.max(1e-4, v));
        const py = py0 + ((maxLog - lv) / (maxLog - minLog)) * ph;
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    };
    plot(res.dpGradNorms, PALETTE.red);
    plot(res.sbpttGradNorms, PALETTE.green, [5, 3]);
    drawPillLabel(
      ctx,
      narrow ? "BPTT (red) vs SBPTT (green)" : "Raw BPTT (red) vs. Truncated SBPTT (green)",
      px0 + pw * 0.5,
      py0 - 10,
      {
        font: narrow
          ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
          : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
        bounds: inner
      }
    );
    ctx.fillStyle = PALETTE.sub;
    ctx.font = narrow ? "600 8.8px ui-monospace, SFMono-Regular, Menlo, monospace" : "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText(narrow ? "t=0 (16 J)" : "early t = 0 (16 J)", px0 + 36, py0 + ph + 14);
    ctx.fillText(narrow ? "t=15 (1 J)" : "late t = 15 (1 J)", px0 + pw - 36, py0 + ph + 14);
    ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = PALETTE.mute;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const logTicks =
      ph >= 42
        ? [
            { lv: 3, label: "10³" },
            { lv: 0, label: "10⁰" },
            { lv: -3, label: "10⁻³" }
          ]
        : [
            { lv: 3, label: "10³" },
            { lv: -3, label: "10⁻³" }
          ];
    for (const lt of logTicks) {
      const ty = clamp(py0 + ((maxLog - lt.lv) / (maxLog - minLog)) * ph, py0 + 5, py0 + ph - 3);
      ctx.fillText(lt.label, px0 - 4, ty);
    }
    return;
  }

  const sub =
    showMethod === "ppo"
      ? "PPO-clip Only"
      : showMethod === "dp"
      ? "DP Adjoint Only"
      : showMethod === "op"
      ? "OP+CFE / DP Convergence"
      : "DP vs. PPO-clip";
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Terminal Error vs. Optimization Step", sub, PALETTE.green);
  const narrow = inner.w < 340;
  const padL = narrow ? 30 : 38;
  const padR = 12;
  const padT = 22;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const showPpo = showMethod === "both" || showMethod === "ppo";
  const showDp = showMethod === "both" || showMethod === "dp" || showMethod === "op";
  const maxE = 1.8;
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  const plot = (arr: number[], color: string, xFracSpan = 1.0) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(px0, py0, pw, ph);
    ctx.clip();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const px = px0 + (i / Math.max(1, arr.length - 1)) * xFracSpan * pw;
      const py = py0 + ph - (v / maxE) * ph;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  };
  const ppoSpan = clamp(ppoBudget / 456, 0.05, 1.0);
  if (showPpo) plot(res.ppoLossCurve, PALETTE.orange, ppoSpan);
  if (showDp) plot(res.dpLossCurve, PALETTE.green, 1.0);
  const errLabel =
    showMethod === "ppo"
      ? `PPO: ${res.ppoTerminalErr.toFixed(2)}`
      : showMethod === "dp"
      ? `DP: ${res.dpTerminalErr.toFixed(2)}`
      : showMethod === "op"
      ? `OP: ${res.opTerminalErr.toFixed(2)}`
      : `DP: ${res.dpTerminalErr.toFixed(2)} · PPO: ${res.ppoTerminalErr.toFixed(2)}`;
  drawPillLabel(ctx, errLabel, px0 + pw * 0.5, py0 - 10, {
    font: narrow
      ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
      : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
    bounds: inner
  });
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const convTicks = ph >= 42 ? [0, 0.9, 1.8] : [0, 1.8];
  for (const ct of convTicks) {
    const ty = clamp(py0 + ph - (ct / maxE) * ph, py0 + 5, py0 + ph - 3);
    ctx.fillText(ct === 0 ? "0" : ct.toFixed(1), px0 - 4, ty);
  }
  ctx.fillStyle = PALETTE.sub;
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  ctx.fillText("0", px0, py0 + ph + 14);
  if (pw >= 80) {
    ctx.textAlign = "center";
    ctx.fillText("228", px0 + pw * 0.5, py0 + ph + 14);
  }
  ctx.textAlign = "right";
  ctx.fillText("456 eps", px0 + pw, py0 + ph + 14);
}

export const lab012DiffPhysControlRl: LabDefinition<Lab012Sim> = {
  slug: "diffphys-control-vs-ppo-rl",
  code: "0.12",
  pillarId: "foundations",
  title: "Differentiable Physics Control vs. PPO RL",
  shortTitle: "DP Control vs. PPO",
  subtitle:
    "Steer a 32-cell 1D Burgers fluid wave into a target profile using exact reverse-mode solver gradients, hierarchical sub-goals (OP + CFE), and black-box PPO-clip policy gradients.",
  tags: ["Robotics", "ML Architecture", "Foundational"],
  previewKind: "pdecontrol",
  controlsSummary:
    "Drag the timeline scrub handle across steps 0..16, raise PPO rollout budget, add hierarchical OP sub-goals, or steepen Nonlinearity / Chaos.",
  landmarkPapers: ["thuerey2021pbdl", "holl2019pdecontrol", "schulman2017ppo", "schnell2024sbptt"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: DP Control vs. PPO",
      body: "Imagine guiding a puff of dye across a closed water tank using tiny underwater jets so that `16` moments later it matches a target silhouette while spending minimal pump power. In this lab, you will explore optimal fluid control: pitting blind black-box reinforcement learning (PPO) against exact differentiable physics (DP), mapping accuracy-versus-energy tradeoffs, splitting long horizons into sub-goals, and stopping chaotic gradient explosion.",
      callout: "Steer a 32-cell 1D Burgers fluid wave into a target profile using exact reverse-mode solver gradients, hierarchical sub-goals (OP + CFE), and black-box PPO-clip policy gradients.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-wave-steering",
      kicker: "Optimal PDE Control",
      title: "Pushing a Fluid Wave Into a New Shape",
      body: "Mathematically, this **optimal PDE control** problem minimizes $J(a) = \\frac{1}{2}\\|u_T - u^*\\|_2^2 + \\frac{\\lambda_f}{2}\\sum_{t=0}^{T-1}\\|a_t\\|_2^2$. Here $u_T$ is the final fluid velocity, $u^*$ is the target shape, $a_t$ are the jet forces, and $\\lambda_f$ prices actuator energy.\n\nOn screen right now, the faint dotted gray bump is the starting 1D Burgers wave $u_0$ pinned still at $x = -1$ and $x = +1$, where taller crests steepen forward (**advection**) while friction smooths sharp peaks (**diffusion**). The dashed black curve is target $u^*$ at final step $t = 16$. Splitting the tank into $N = 32$ cells over $T = 16$ steps creates $32 \\times 16 = 512$ coupled continuous knobs $a_{t,i}$. Drag the bottom $t = 0\\text{..}16$ scrub dot anytime to replay frames. Next, we see how black-box RL searches this space without fluid derivatives.",
      callout: "$32$ spatial actuators $\\times 16$ steps $= 512$ continuous knobs governed by $J(a) = \\frac{1}{2}\\|u_T - u^*\\|_2^2 + \\frac{\\lambda_f}{2}\\sum \\|a_t\\|_2^2$.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "setup",
      hudIndices: [0, 2],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-ppo-variance",
      kicker: "Model-Free RL",
      title: "Black-Box PPO Explores Blindly Without Derivatives",
      body: "Slide 1 framed our `512`-knob fluid steering problem. What if the fluid simulator is a closed legacy binary whose internal math you cannot differentiate? **Model-free Reinforcement Learning** (**RL**) treats the engine as an opaque black box.\n\nHere we run **Proximal Policy Optimization** (**PPO-clip**). To keep search tractable, the policy compresses control into a `6`-mode spatial basis, tries random Gaussian nudges over a `16`-step episode, and receives just **one scalar score** rating final match and energy spent. To avoid destructive jumps from one lucky rollout, PPO estimates credit via **Generalized Advantage Estimation** (**GAE**) and maximizes the clipped surrogate $L^{\\mathrm{CLIP}}(\\theta) = \\mathbb{E}[\\min(r_t A_t,\\; \\operatorname{clip}(r_t, 1-\\epsilon, 1+\\epsilon)A_t)]$, bounding probability ratio $r_t = \\pi_{\\mathrm{new}} / \\pi_{\\mathrm{old}}$.\n\nOn the right **Terminal Error vs. Optimization Step** chart, orange `PPO` drops slowly and noisily. That jagged crawl is a **zero-order Monte Carlo variance artifact**, not a flaw in fluid physics. Next, we contrast blind search against exact solver derivatives.",
      callout: "Model-free RL works on non-differentiable black-box engines, yet suffers high Monte Carlo variance across continuous actions.",
      presetPatch: { method: "ppo", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-dp-adjoint",
      kicker: "Exact Adjoint Gradients",
      title: "Differentiable Physics Tells Every Cell How to Push",
      body: "Slide 2 showed why black-box PPO climbs slowly: guessing among `512` continuous pushes from one scalar episode grade creates high Monte Carlo variance. Now open the simulator up with **Differentiable Physics** (**DP**), extending the reverse-mode VJP machinery from Lab `0.10`.\n\nStarting from terminal mismatch $\\lambda_T = u_T - u^*$, exact reverse-mode recursion $\\lambda_t = (\\partial \\mathcal{P} / \\partial u_t)^T \\lambda_{t+1}$ hands every cell-step $(t, i)$ its exact sensitivity $\\partial J / \\partial a_{t,i}$ in a single backward pass.\n\nInspect both panels on screen right now. On the left waveform, green `DP` hugs the dashed black target $u^*$ closely while orange `PPO` lags behind. On the right convergence curve, green `DP` plunges smoothly toward near-zero error in a handful of steps while wasting far less jet energy. Yet exact gradients are not invincible forever: next, we inspect the chaotic regime where long backward chains break.",
      callout: "One reverse-mode adjoint sweep computes all $512$ exact partial derivatives $\\partial J / \\partial a_{t,i}$ simultaneously at zero sampling variance.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [0, 1, 2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-chaos-sbptt",
      kicker: "Long-Horizon Tradeoff",
      title: "When Long Backpropagation Through Time Explodes",
      body: "Slides 2 and 3 showed how decisively exact adjoints beat black-box RL on smooth horizons. Yet every tool has a breaking point. When nonlinear advection turns chaotic and pushes the per-step stretch factor (Jacobian spectral radius) above `1` ($\\rho_{\\max} > 1$), chaining `16` Jacobians backward via **Backpropagation Through Time** (**BPTT**) explodes norms exponentially as $\\|\\prod_{j=t}^{T} J_j\\| \\sim \\rho_{\\max}^{T-t}$. As a gut check, even a modest stretch $\\rho_{\\max} = 1.3$ multiplies `16` steps backward by $1.3^{16} \\approx 67\\times$! That spike is real **dynamical-chaos sensitivity** (Lyapunov amplification) colliding with long unrolls.\n\nOver the next four interactive experiments, you will map this honest tradeoff end to end. First, test PPO's sample-efficiency scaling against DP. Second, map the accuracy-versus-energy Pareto frontier via $\\lambda_f$. Third, shorten long horizons into smooth intermediate waypoints using an **Objective Planner** (**OP**) and **Control Force Estimator** (**CFE**). Finally, trigger chaotic dynamics where raw `BPTT` explodes and windowed **Stabilized BPTT** (**SBPTT**) restores bounded gradients.",
      callout: "Honest engineering tradeoff: exact DP dominates smooth horizons; OP sub-goals, SBPTT, or RL stabilize chaotic and discontinuous regimes.",
      presetPatch: { method: "both", effortWeight: 0.001, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [0, 1, 2, 3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    method: "both",
    effortWeight: 0.001,
    subgoalLevels: 1,
    chaosGain: 1.0,
    ppoBudget: 96
  },
  controls: [
    {
      kind: "segment",
      key: "method",
      label: "Active Controller",
      options: [
        { value: "both", label: "DP vs PPO" },
        { value: "dp", label: "DP Only" },
        { value: "ppo", label: "PPO Only" },
        { value: "op", label: "OP+CFE" }
      ]
    },
    { kind: "slider", key: "ppoBudget", label: "PPO Rollout Budget", min: 48, max: 456, step: 24, format: (v) => `${Math.round(v)} eps` },
    { kind: "slider", key: "effortWeight", label: "Force Penalty (λ_f)", min: 0.0005, max: 0.04, step: 0.0005, format: (v) => v.toFixed(4) },
    { kind: "slider", key: "subgoalLevels", label: "OP Sub-Goal Splits", min: 1, max: 4, step: 1, format: (v) => `${Math.round(v)}` },
    { kind: "slider", key: "chaosGain", label: "Nonlinearity / Chaos", min: 0.6, max: 2.8, step: 0.1, format: (v) => v.toFixed(1) }
  ],
  presets: [
    {
      id: "low-budget-ppo",
      label: "DP vs Low-Budget PPO",
      description: "At 96 PPO episodes, exact adjoints beat black-box exploration decisively.",
      params: { method: "both", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 }
    },
    {
      id: "high-budget-ppo",
      label: "High-Budget PPO (456 eps)",
      description: "More policy-gradient rollouts gradually narrow the gap without solver derivatives.",
      params: { method: "both", ppoBudget: 456, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 }
    },
    {
      id: "hierarchical-op-cfe",
      label: "Hierarchical OP + CFE (4 splits)",
      description: "Predictor-corrector sub-goals break long fluid control into short smooth stages.",
      params: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 }
    },
    {
      id: "chaotic-bptt-spike",
      label: "Chaotic Raw BPTT Spike",
      description: "Strong nonlinearity amplifies unclipped adjoint norms toward early time t = 0.",
      params: { method: "op", chaosGain: 2.6, subgoalLevels: 4, effortWeight: 0.025 }
    }
  ],
  steps: [
    {
      id: "step-1-dp-vs-ppo",
      title: "Compare Sample Efficiency: PPO Budget vs. Exact DP",
      body: "On screen right now, green **DP** differentiates through all `512` cell-step forces $a_{t,i}$ and tracks target $u^*$ tightly, whereas orange **PPO** explores its compressed `6`-mode spatial policy with only `72` scalar-scored episodes and lags far behind on both the waveform and the convergence curve.\n\nA colleague sees that `72`-episode shortfall and claims that because `6` spatial modes is a tiny policy space, giving PPO a `4x` larger rollout budget (past `288` episodes) will quickly match DP's tracking accuracy. Test their claim in a high-budget exploration regime and scrub the $t = 0\\text{..}16$ timeline handle to measure how fast Monte Carlo policy gradients actually close the gap.",
      tryPrompt: "Test the colleague's sample-efficiency claim by evaluating PPO in a high multi-hundred-episode rollout regime and comparing its tracked wave against exact DP.",
      presetPatch: { method: "both", ppoBudget: 72, effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 1],
      visibleControls: ["ppoBudget", "method"],
      goal: {
        prompt: "Evaluate PPO in a high-budget exploration regime well past the midpoint of the rollout axis to compare high-budget RL against exact DP.",
        hint: "Because Monte Carlo policy-gradient standard error shrinks only as $1/\\sqrt{N_{\\mathrm{eps}}}$, what happens to orange terminal error when rollout budget scales well past `228` episodes?",
        check: (_sim, p) => Number(p.ppoBudget) >= 288,
        progressText: (_sim, p) => `Budget = ${Math.round(Number(p.ppoBudget))} eps`
      },
      microCheck: {
        question:
          "Why does black-box PPO-clip require hundreds of rollouts on this 32-cell wave task even after compressing the action space from `512` knobs down to a `6`-mode spatial basis?",
        options: [
          "PPO cannot represent negative control forces in continuous fluid domains.",
          "PPO receives only a scalar episode reward and must infer ascent directions from noisy random action perturbations, whereas DP delivers exact sensitivities for all `512` actuators in one backward pass.",
          "PPO ignores terminal target mismatch $u_T - u^*$ whenever physical viscosity is nonzero.",
          "PPO must factor a $512\\times 512$ singular value decomposition after every rollout."
        ],
        correctIndex: 1,
        hint: "How much directional information does one scalar end-of-episode grade carry compared to `512` exact analytic partial derivatives from one reverse-mode pass?",
        explanation:
          "Model-free policy gradients infer ascent directions purely from stochastic perturbations weighted by scalar advantage, shrinking standard error only as $1/\\sqrt{N_{\\mathrm{eps}}}$. Differentiable physics backpropagates straight through the Burgers equations to deliver noise-free analytic credit to every cell and step at once."
      },
      whyExplanation:
        "You just refuted the quick-catchup claim and quantified the sample-efficiency gap between zero-order RL and first-order differentiable physics. Even inside a `6`-mode spatial basis, estimating ascent directions from noisy scalar returns shrinks standard error only as $1/\\sqrt{N_{\\mathrm{eps}}}$ (quadrupling rollouts halves gradient noise), leaving PPO far behind exact reverse-mode adjoints even past `288` episodes. The honest engineering tradeoff: PPO remains essential when simulators are closed binaries or contain discontinuous contact cliffs where exact VJPs do not exist.",
      takeaway: "Model-free RL requires orders of magnitude more simulator rollouts than Differentiable Physics whenever exact solver derivatives exist.",
      formalization: {
        label: "PPO-Clip Objective vs. DP Adjoint",
        formula: "L^{\\text{CLIP}}(\\theta) = \\mathbb{E}\\!\\left[\\min(r_t A_t,\\; \\operatorname{clip}(r_t, 1-\\epsilon, 1+\\epsilon) A_t)\\right]",
        note: "Advantage $A_t$ estimates credit stochastically via Generalized Advantage Estimation (GAE) rather than differentiating the PDE.",
        citations: ["schulman2017ppo", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-effort-tradeoff",
      title: "Trade Terminal Accuracy Against Actuator Energy",
      body: "In Step 1, pump energy was nearly free ($\\lambda_f = 0.001$), so green **DP** fired aggressive jet forces at every cell to trace every sharp corner of $u^*$. Real thrusters and robotic actuators have strict power limits, governed by $J(a) = \\frac{1}{2}\\|u_T - u^*\\|_2^2 + \\frac{\\lambda_f}{2} \\sum_{t=0}^{T-1} \\|a_t\\|_2^2$, where **Force Penalty** $\\lambda_f$ prices energy relative to terminal tracking error.\n\nA student looks at this baseline and claims that making actuator effort `20x` more expensive will destroy wave tracking completely, driving terminal error up by roughly `20x` just to save a tiny fraction of pump power. Put their claim to the test in a strongly energy-constrained regime (`>= 20x` stronger force regularization than baseline) and compare the drop in total actuator energy against the change in terminal wave alignment.",
      tryPrompt: "Falsify the student's `20x` degradation claim by testing a strongly energy-constrained control regime and comparing actuator effort savings against terminal wave accuracy.",
      presetPatch: { method: "dp", effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 2],
      visibleControls: ["effortWeight", "method"],
      showInspectorInGuided: true,
      goal: {
        prompt: "Test a strongly energy-constrained control regime (`>= 20x` baseline force regularization) to measure the accuracy-versus-effort Pareto tradeoff.",
        hint: "In $J(a) = \\frac{1}{2}\\|u_T - u^*\\|_2^2 + \\frac{\\lambda_f}{2}\\sum \\|a_t\\|_2^2$, doubling a force spike quadruples its squared cost; how does pricing $\\lambda_f$ far above `0.001` reshape peak spikes versus overall wave tracking?",
        check: (_sim, p) => Number(p.effortWeight) >= 0.02,
        progressText: (_sim, p) => `λ_f = ${Number(p.effortWeight).toFixed(4)}`
      },
      whyExplanation:
        "You just refuted the `20x` ruin claim and mapped the smooth **Pareto frontier** between tracking precision and actuator power. Because force enters quadratically as $\\frac{\\lambda_f}{2}\\|a_t\\|_2^2$, cutting a sharp spike in half and spreading that impulse across two steps cuts energy cost by `2x`, letting the optimizer prune wasteful spikes and ride passive Burgers advection for huge energy savings at only modest terminal error. The honest tradeoff: pushing $\\lambda_f$ too high eventually under-actuates the fluid and leaves the wave short of $u^*$.",
      takeaway: "Optimal control trades terminal tracking fidelity against quadratic actuator energy along a smooth Pareto frontier inside a unified differentiable objective.",
      formalization: {
        label: "Regularized Burgers Control Cost",
        formula: "J(a) = \\tfrac{1}{2}\\|u_T - u^*\\|_2^2 + \\tfrac{\\lambda_f}{2} \\sum_{t=0}^{T-1} \\|a_t\\|_2^2",
        note: "Mirrors the terminal target plus step-wise quadratic force penalty used in differentiable PDE control benchmarks.",
        citations: ["thuerey2021pbdl"]
      }
    },
    {
      id: "step-3-op-subgoals",
      title: "Break Long Horizons Into OP + CFE Sub-Goals",
      bridgePages: [
        {
          id: "bridge-012-op",
          kicker: "Concept Bridge 3A",
          title: "Predictor-Corrector Control Planning (OP + CFE)",
          body: "Steps 1 and 2 ran one monolithic `16`-step optimization from $t = 0$ straight to $t = 16$. On longer or strongly nonlinear fluid horizons, pushing gradients through dozens of coupled advection steps at once becomes badly conditioned and traps gradient descent in poor local minima.\n\nHierarchical differentiable control breaks that wall with two cooperating modules. First, an **Objective Planner** (**OP**) sketches intermediate checkpoint wave shapes along the timeline (faint purple dashed curves at midpoints like $t = 4, 8, 12$). Second, a **Control Force Estimator** (**CFE**) runs short, well-conditioned adjoint solves from one checkpoint to the next ($u_{t_k} \\to u^*_{t_{k+1}}$).\n\nThat cuts every local backward gradient chain from $T$ down to $T / 2^{L-1}$ while steering smoothly toward $u^*$.",
          callout: "Faint purple dashed curves show intermediate OP checkpoint waves subdividing the `16`-step trajectory into short adjoint legs.",
          presetPatch: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 },
          canvasStage: "compare",
          hudIndices: [0, 2],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, **OP+CFE** runs with just `1` monolithic unsplit segment across all `16` steps, leaving zero faint purple dashed intermediate checkpoint waves and forcing local `CFE` gradients to span the entire nonlinear horizon in one shot.\n\nA colleague argues that adding intermediate checkpoint sub-goals can only degrade control because every waypoint constrains the wave into an artificial detour, whereas one unsplit `16`-step shooting pass is always cleaner. Test their claim by evaluating a multi-stage waypoint hierarchy (`>= 3` splits) under **OP+CFE** and scrubbing the timeline handle to inspect how the purple controlled wave transitions cleanly across intermediate checkpoints into $u^*$.",
      tryPrompt: "Test the colleague's detour claim by partitioning the `16`-step trajectory into a multi-stage OP+CFE waypoint hierarchy and inspecting how the wave tracks intermediate checkpoints to $u^*$.",
      presetPatch: { method: "op", subgoalLevels: 1, effortWeight: 0.025, chaosGain: 1.2 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 2],
      visibleControls: ["method", "subgoalLevels"],
      goal: {
        prompt: "Build a multi-stage OP+CFE hierarchy with multiple intermediate checkpoint waves subdividing the `16`-step horizon.",
        hint: "If one unsplit `16`-step adjoint chain compounds nonlinear curvature across all `16` steps, how does partitioning into more OP sub-goal splits shorten each local CFE adjoint leg?",
        check: (_sim, p) => String(p.method) === "op" && Number(p.subgoalLevels) >= 3,
        progressText: (_sim, p) => `Mode=${String(p.method)}, Splits=${Math.round(Number(p.subgoalLevels))}`
      },
      whyExplanation:
        "You just refuted the detour claim on nonlinear fluid steering. Partitioning a `16`-step Burgers horizon into three or four dyadic sub-goal stages cuts maximum local adjoint chain depth proportionally, keeping each `CFE` optimization well-conditioned while `OP` predicts physically reachable intermediate waves. The honest engineering tradeoff: hierarchical control depends on `OP` proposing physically reachable waypoints; if a learned planner predicts unreachable states, `CFE` wastes effort chasing flawed midpoints.",
      takeaway: "Hierarchical OP + CFE planning divides long nonlinear control horizons into short, well-conditioned differentiable segments.",
      formalization: {
        label: "Hierarchical Dyadic Objective Planning",
        formula: "u_{t_{k}} \\xrightarrow{\\text{CFE}} u^*_{t_{k+1}} = \\operatorname{OP}(u_{t_k}, u^*)",
        note: "Recursive midpoint targets keep each adjoint segment short while tracking the final global goal.",
        citations: ["holl2019pdecontrol"]
      }
    },
    {
      id: "step-4-chaos-sbptt",
      title: "Stop Exploding Adjoints With Truncated SBPTT",
      bridgePages: [
        {
          id: "bridge-012-sbptt",
          kicker: "Concept Bridge 4A",
          title: "Why Backward Gradients Explode Toward t = 0 (BPTT vs. SBPTT)",
          body: "Now inspect what happens *inside* the backward gradient pass when fluid dynamics turn strongly nonlinear or chaotic. Read the right **Backward Gradient Norm** chart ($\\log_{10}\\|\\partial J / \\partial a_t\\|$) from **right to left**, moving backward from terminal error at $t = 16$. Late step $t = 15$ multiplies by just `1` step Jacobian, while early step $t = 0$ multiplies **`16` step Jacobians chained together**.\n\nWhen convective nonlinearity pushes per-step stretch (spectral radius) $\\rho_{\\max} > 1$, that chained product grows exponentially as $\\rho_{\\max}^{T - t}$. Red raw **BPTT** shoots sharply upward on the left edge (real Lyapunov chaos colliding with long unrolls).\n\n**Stabilized Backpropagation Through Time** (**SBPTT**, green dashed) truncates and rescales backward gradient windows to keep norms bounded. While the left panel tracks the controlled wave profile, the right panel isolates raw `BPTT` against bounded `SBPTT` across $t = 0\\text{..}15$.",
          callout: "Look near the left edge ($t = 0$): `16` chained Jacobians turn modest chaos ($\\rho_{\\max} > 1$) into exponential gradient spikes.",
          presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 2.5, effortWeight: 0.025 },
          canvasStage: "grad",
          hudIndices: [3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, convective nonlinearity is mild (`1.1`), so both red raw **BPTT** and green dashed **SBPTT** remain well-behaved across all `16` steps.\n\nAn engineer sees exact adjoints winning Step 1 and makes two claims: first, that exact unclipped `BPTT` stays strictly well-behaved at *any* convective nonlinearity because the Burgers PDE is smooth; and second, that if gradients ever grow large, they should spike largest near late step $t = 15$ right next to the terminal loss. Test both halves of their claim in the strongly chaotic convective regime until raw `BPTT` explodes far above bounded `SBPTT`, and check *which* end of the time axis blows up.",
      tryPrompt: "Test both halves of the engineer's claim by finding a chaotic convective regime where raw BPTT explodes above bounded SBPTT, and identify which end of $t = 0\\text{..}15$ spikes highest.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 1.1, effortWeight: 0.025 },
      canvasStage: "grad",
      focusHandles: ["step-scrub"],
      hudIndices: [3],
      visibleControls: ["chaosGain", "subgoalLevels"],
      goal: {
        prompt: "Find the chaotic convective regime where raw BPTT gradient norms spike exponentially above bounded SBPTT.",
        hint: "When strong nonlinearity pushes per-step stretch $\\rho_{\\max} > 1$, how many Jacobians multiply together backward from $t = 16$ to reach $t = 0$ versus $t = 15$?",
        check: (sim, p) => {
          ensureSim012(sim, p);
          return Number(p.chaosGain) >= 2.2 && Math.max(...sim.res.dpGradNorms) > Math.max(...sim.res.sbpttGradNorms);
        },
        progressText: (sim, p) => {
          ensureSim012(sim, p);
          return `Gain=${Number(p.chaosGain).toFixed(1)}, PeakBPTT=${Math.max(...sim.res.dpGradNorms).toFixed(1)}`;
        }
      },
      whyExplanation:
        "You just refuted both halves of the engineer's claim by triggering Lyapunov-style gradient explosion inside a smooth differentiable simulator. Once strong convective nonlinearity pushes per-step Jacobian stretch $\\rho_{\\max} > 1$, chaining `16` Jacobians backward from $t = 16$ amplifies norms exponentially as $\\rho_{\\max}^{T - t}$, peaking violently at early time $t = 0$ rather than $t = 15$. Windowed `SBPTT` rescales backward factors to cap variance at the honest tradeoff of introducing long-range credit-assignment bias.",
      takeaway: "On chaotic or discontinuous systems, raw long-horizon BPTT explodes toward $t = 0$; SBPTT truncation, OP sub-goals, or stochastic RL restore stable learning.",
      formalization: {
        label: "Truncated Gradient Horizon (SBPTT)",
        formula: "\\left\\|\\prod_{j=t}^{T} J_j\\right\\| \\sim \\rho_{\\max}^{\\,T - t}",
        note: "When spectral radius $\\rho_{\\max} > 1$, unrolled adjoint gradients explode exponentially backward in time.",
        citations: ["schnell2024sbptt", "holl2019pdecontrol"]
      },
      microCheck: {
        question: "When should an engineer favor PPO-style RL or truncated `SBPTT` over raw unrolled `BPTT` across 16+ simulation steps?",
        options: [
          "Whenever the dynamics are linear, smooth, and contractive ($\\rho_{\\max} < 1$).",
          "When the simulator is a non-differentiable black box, contains discontinuous contact cliffs, or exhibits chaotic Jacobians ($\\rho_{\\max} > 1$) whose long product explodes.",
          "Whenever exact discrete reverse-mode adjoints have zero sampling variance.",
          "Whenever actuator effort penalty $\\lambda_f > 0$, because quadratic force costs break reverse-mode autodiff."
        ],
        correctIndex: 1,
        hint: "What happens to a `16`-step product of Jacobians when derivatives are unavailable, jump discontinuously at contact, or stretch by $\\rho_{\\max} > 1$ every step?",
        explanation:
          "Raw `BPTT` excels on smooth differentiable horizons with bounded Jacobians, but cannot differentiate opaque binaries and explodes exponentially on chaotic dynamics ($\\rho_{\\max} > 1$). Windowed `SBPTT`, hierarchical sub-goals, or stochastic RL handle those regimes safely."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab012-q1",
      title: "Sample-Efficiency Scaling: PPO vs. DP",
      question: "On 32-cell Burgers control, PPO compresses actions to `6` spatial modes yet still trails DP after `72` episodes. If you quadruple PPO's rollout budget (`4x` more episodes), how much does its Monte Carlo policy-gradient standard error shrink, and why does DP avoid this tax?",
      options: [
        "PPO gradient noise drops `4x`, matching exact DP because policy-gradient variance scales as $1/N_{\\mathrm{eps}}^2$.",
        "PPO gradient standard error shrinks only `2x` ($\\propto 1/\\sqrt{N_{\\mathrm{eps}}}$) because it infers directions from noisy scalar returns, whereas one DP backward pass gives exact sensitivities for all `512` knobs.",
        "PPO gradient noise drops to zero at `288` episodes because `6` spatial modes span an orthogonal basis.",
        "Quadrupling episodes increases PPO variance `2x` because GAE sums more time steps per trajectory."
      ],
      correctIndex: 1,
      hint: "In $\\mathrm{Var}(\\hat{g}_{\\mathrm{PPO}}) \\propto d_{\\mathrm{act}} T / N_{\\mathrm{eps}}$, how does standard error (the square root of variance) change when $N_{\\mathrm{eps}}$ quadruples?",
      explanation:
        "Monte Carlo variance shrinks inversely with $N_{\\mathrm{eps}}$, so standard error shrinks only as $1/\\sqrt{N_{\\mathrm{eps}}}$ (`2x` lower for `4x` more rollouts). Differentiable physics computes exact analytic sensitivities $\\partial J / \\partial a_{t,i}$ for all `512` actuators in $O(T)$ cost with zero sampling noise.",
      presetPatch: { method: "both", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [0, 1]
    },
    {
      id: "lab012-q2",
      title: "Flaw-Finding in PPO Clipping",
      question: "A student argues that raising PPO's clip parameter from $\\epsilon = 0.2$ to $\\epsilon = 10$ will strictly speed up learning on Burgers control because the policy can take larger steps along positive advantage estimates. What fails when $\\epsilon$ is made huge?",
      options: [
        "Removing the tight trust region around $r_t = \\pi_\\theta / \\pi_{\\mathrm{old}} \\approx 1$ lets one noisy rollout batch push the policy far off-distribution, collapsing control performance.",
        "Raising $\\epsilon$ forces PPO to compute exact second-order Hessian inverses at every step.",
        "Setting $\\epsilon = 10$ turns off Generalized Advantage Estimation and zeroes out all rewards.",
        "Larger $\\epsilon$ violates the explicit CFL stability condition of the Burgers PDE solver."
      ],
      correctIndex: 0,
      hint: "What does $r_t = \\pi_\\theta(a_t \\mid s_t) / \\pi_{\\mathrm{old}}(a_t \\mid s_t)$ measure, and why is an importance-sampled surrogate accurate only close to $r_t = 1$?",
      explanation:
        "Clipping $r_t \\in [1-\\epsilon, 1+\\epsilon]$ enforces a conservative first-order trust region around the data-collecting policy $\\pi_{\\mathrm{old}}$. Widening $\\epsilon$ to `10` removes that safeguard, letting high-variance scalar advantage noise trigger destructive policy updates.",
      presetPatch: { method: "ppo", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [1]
    },
    {
      id: "lab012-q3",
      title: "Dyadic Scaling of OP + CFE",
      question: "A `32`-step nonlinear fluid control task uses hierarchical `OP + CFE` at recursive dyadic depth $L = 3$ (`4` segments). How does this change maximum local adjoint chain length, and what does each module own?",
      options: [
        "Adjoint chain length stays `32` because OP differentiates end-to-end while CFE applies PPO clipping.",
        "Adjoint chain length doubles to `64` because every waypoint runs both forward and backward sweeps twice.",
        "OP predicts reachable intermediate checkpoint states while CFE solves short `8`-step local force legs, cutting maximum adjoint chain length `4x` from `32` to `8`.",
        "OP sets all actuator forces directly to zero while CFE replaces Burgers advection with linear diffusion."
      ],
      correctIndex: 2,
      hint: "If $2^{L-1} = 4$ equal segments partition a `32`-step trajectory, how many steps long is each local CFE adjoint chain?",
      explanation:
        "Splitting a `32`-step horizon into $2^{3-1} = 4$ sub-goal intervals via `OP` reduces every local `CFE` adjoint pass from `32` steps to `8` steps, keeping gradients well-conditioned and routing around nonlinear local minima.",
      presetPatch: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 },
      canvasStage: "compare",
      hudIndices: [0, 2]
    },
    {
      id: "lab012-q4",
      title: "Quadratic Force Penalty Math",
      question: "Suppose an actuator must deliver total impulse $A$ to push a wave crest. Under quadratic force regularization $\\frac{\\lambda_f}{2}\\sum_t a_t^2$, how does total energy penalty change if the controller spreads impulse $A$ evenly across `4` steps ($a_t = A/4$) instead of firing one single spike ($a_0 = A$)?",
      options: [
        "The penalty stays identical (`A^2`) because the total impulse $\\sum_t a_t = A$ is conserved.",
        "The penalty quadruples (`4x` higher) because actuators fire on four separate steps instead of one.",
        "The penalty drops by half (`2x` lower) because spreading only affects odd time steps.",
        "The penalty drops `4x` ($4 \\times (A/4)^2 = A^2/4$ vs. $A^2$), which is why higher $\\lambda_f$ smooths actuation across the horizon."
      ],
      correctIndex: 3,
      hint: "Compare the sum of squares $A^2$ for a single spike against $4 \\cdot (A/4)^2$ when the same total push is split evenly across `4` steps?",
      explanation:
        "By convexity of $a^2$ (Cauchy-Schwarz), spreading total impulse $A$ equally across $K$ steps cuts $\\sum a_t^2$ by exact factor $K$ (`4x` here). Raising $\\lambda_f$ therefore penalizes sharp spikes heavily and favors smooth, lower-energy forcing.",
      presetPatch: { method: "dp", effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [0, 2]
    },
    {
      id: "lab012-q5",
      title: "Quantitative Chaotic BPTT Explosion",
      question: "In a chaotic fluid rollout of $T = 16$ steps with per-step Jacobian spectral radius $\\rho_{\\max} = 1.5$, compare the raw `BPTT` gradient amplification factor at early step $t = 0$ versus late step $t = 15$.",
      options: [
        "Early step $t = 0$ suffers $\\rho_{\\max}^{16} = 1.5^{16} \\approx 657\\times$ amplification across `16` chained Jacobians, whereas late step $t = 15$ sees only $1.5^1 = 1.5\\times$.",
        "Late step $t = 15$ spikes `657x` higher because it sits closest to the terminal error $u_{16} - u^*$.",
        "Both $t = 0$ and $t = 15$ see identical amplification ($1.5\\times$) because reverse-mode adjoints normalize automatically at each step.",
        "Early step $t = 0$ shrinks by $1.5^{-16} \\approx 0.0015$ whenever $\\rho_{\\max} > 1$."
      ],
      correctIndex: 0,
      hint: "Evaluate $\\rho_{\\max}^{T - t} = 1.5^{16 - t}$ at $t = 0$ versus $t = 15$: which time step sits at the end of the longer Jacobian chain?",
      explanation:
        "Terminal error at $t = 16$ propagates backward through $T - t$ multiplied Jacobians. At $t = 15$, only $1$ step stretches the adjoint ($1.5\\times$), whereas at $t = 0$, $16$ consecutive stretches compound to $1.5^{16} \\approx 657\\times$, driving the left-edge raw BPTT explosion cured by SBPTT.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 2.5, effortWeight: 0.025 },
      canvasStage: "grad",
      hudIndices: [3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-012-intro-1",
      slideIds: ["intro-0-overview", "intro-1-wave-steering"],
      title: "Discrete Pontryagin Hamiltonian & Non-Convexity of Burgers Control",
      category: "theory",
      markdown:
        "In discrete optimal control of a `32`-cell Burgers fluid over $T = 16$ steps [@thuerey2021pbdl], actuators $a \\in \\mathbb{R}^{T \\times N}$ enter $u_{t+1} = \\mathcal{P}(u_t, a_t)$. Forming the discrete Pontryagin Hamiltonian $H_t = \\frac{\\lambda_f}{2}\\|a_t\\|_2^2 + \\lambda_{t+1}^T \\mathcal{P}(u_t, a_t)$ gives first-order KKT optimality conditions across all $512$ controls. Crucially, even though $J(a)$ is strictly quadratic in $(u_T, a)$, nonlinear advection $u\\partial_x u$ makes $u_T(a)$ nonlinear and $J(a)$ non-convex, creating local minima when horizons lengthen.",
      formula: "\\min_{a_0,\\dots,a_{T-1}} J(a) = \\frac{1}{2}\\|u_T(a) - u^*\\|_2^2 + \\frac{\\lambda_f}{2}\\sum_{t=0}^{T-1}\\|a_t\\|_2^2",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-012-intro-2",
      slideId: "intro-2-ppo-variance",
      title: "PPO-Clip Trust Region, GAE(λ) & Zero-Order Gradient Variance",
      category: "architecture",
      markdown:
        "Proximal Policy Optimization [@schulman2017ppo] optimizes stochastic policy $\\pi_\\theta(a_t \\mid s_t)$ without differentiating dynamics by weighting score-function gradients with Generalized Advantage Estimates $A_t^{\\mathrm{GAE}(\\gamma, \\lambda)}$ [@schulman2016gae]. Here $\\lambda \\in [0, 1]$ tunes the bias-variance tradeoff of temporal-difference bootstrapping, while clipping $r_t = \\pi_\\theta / \\pi_{\\mathrm{old}}$ approximates TRPO's KL trust region in $O(1)$ extra compute. Still, score-function gradient variance scales linearly with action dimension and horizon [@sutton2018rl; @thuerey2021pbdl], forcing low-dimensional spatial bases.",
      formula: "\\nabla_\\theta J(\\theta) = \\mathbb{E}_{\\tau \\sim \\pi_\\theta}\\!\\left[\\sum_{t=0}^{T-1} \\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)\\, A_t^{\\mathrm{GAE}}\\right]",
      citations: ["schulman2017ppo", "schulman2016gae", "thuerey2021pbdl", "sutton2018rl"]
    },
    {
      id: "dd-012-intro-3",
      slideId: "intro-3-dp-adjoint",
      title: "Reverse-Mode vs. Forward-Mode Complexity & Memory Checkpointing",
      category: "theory",
      markdown:
        "For scalar cost $J(a)$ and $N T = 512$ control inputs, forward-mode differentiation (or finite differences) requires $O(N T)$ forward simulations per gradient step, whereas discrete reverse-mode adjoints propagate $\\lambda_t = (\\partial \\mathcal{P} / \\partial u_t)^T \\lambda_{t+1}$ backward from $\\lambda_T = u_T - u^*$ in $O(T)$ cost, completely independent of control dimension $N$ [@thuerey2021pbdl; @holl2019pdecontrol]. The systems tradeoff is activation storage: caching all $T$ fluid states for nonlinear VJPs requires $O(T N)$ memory unless binomial checkpointing trades extra forward recomputation for $O(N \\log T)$ VRAM.",
      formula: "\\lambda_t = \\left(\\frac{\\partial \\mathcal{P}}{\\partial u_t}\\right)^T \\lambda_{t+1}, \\qquad \\frac{\\partial J}{\\partial a_t} = \\left(\\frac{\\partial \\mathcal{P}}{\\partial a_t}\\right)^T \\lambda_{t+1} + \\lambda_f a_t",
      citations: ["thuerey2021pbdl", "holl2019pdecontrol"]
    },
    {
      id: "dd-012-intro-4",
      slideId: "intro-4-chaos-sbptt",
      title: "Smooth vs. Chaotic vs. Non-Smooth Contact Regimes",
      category: "systems",
      markdown:
        "No single optimizer dominates every physical control regime [@thuerey2021pbdl; @schnell2024sbptt]. On smooth differentiable horizons ($\\rho_{\\max} \\le 1$), direct adjoints win by orders of magnitude; on long nonlinear horizons, `OP + CFE` [@holl2019pdecontrol] breaks local-minimum traps; on chaotic attractors ($\\rho_{\\max} > 1$), `SBPTT` [@schnell2024sbptt] bounds exploding chains. A distinct edge case is rigid-body contact or switching events, where discontinuous step functions yield zero or Dirac-spike gradients, making randomized smoothing or black-box `PPO` [@schulman2017ppo] essential complements.",
      formula: "\\text{Regime Guide: } \\rho_{\\max} \\le 1 \\Rightarrow \\text{DP / OP+CFE}, \\quad \\rho_{\\max} > 1 \\text{ or nonsmooth} \\Rightarrow \\text{SBPTT / RL}",
      citations: ["thuerey2021pbdl", "holl2019pdecontrol", "schnell2024sbptt", "schulman2017ppo"]
    },
    {
      id: "dd-012-step-1",
      slideId: "step-1-dp-vs-ppo",
      title: "Action-Basis Projection Bias vs. Policy-Gradient Variance",
      category: "theory",
      markdown:
        "In Thuerey et al.'s Burgers RL benchmark [@thuerey2021pbdl] ($N = 32$, $\\nu = 0.003$, $\\Delta t = 0.03$), projecting `32` cell forces onto a `6`-mode spatial basis slashes PPO's policy-gradient variance by roughly `5x`, yet introduces irreducible **projection bias**: sharp high-wavenumber features of $u^*$ outside the `6`-mode span cannot be actuated accurately regardless of episode budget [@schulman2017ppo]. Exact DP keeps all `512` degrees of freedom active at zero sampling variance because reverse-mode cost does not grow with action dimension.",
      formula: "\\mathrm{Var}(\\hat{g}_{\\text{PPO}}) \\propto \\frac{d_{\\text{act}} T}{N_{\\text{eps}}} \\gg \\mathrm{Var}(g_{\\text{DP}}) = 0",
      citations: ["thuerey2021pbdl", "schulman2017ppo"]
    },
    {
      id: "dd-012-step-2",
      slideId: "step-2-effort-tradeoff",
      title: "Cauchy-Schwarz Proof of Minimum-Energy Smooth Forcing",
      category: "theory",
      markdown:
        "Setting $\\partial J / \\partial a_t = 0$ yields the LQR-style optimality condition $a_t^* = -\\frac{1}{\\lambda_f}(\\partial \\mathcal{P}/\\partial a_t)^T \\lambda_{t+1}$ [@thuerey2021pbdl]. By Cauchy-Schwarz, for any fixed total impulse $\\sum_{t=0}^{T-1} a_t = A$, the quadratic effort obeys $\\sum_{t=0}^{T-1} a_t^2 \\ge A^2 / T$, with strict equality only when forcing is uniform across all $T$ steps ($a_t = A / T$). Raising $\\lambda_f$ therefore cuts energy disproportionately by smoothing sharp spikes and leveraging passive fluid advection.",
      formula: "\\sum_{t=0}^{T-1} a_t^2 \\ge \\frac{1}{T}\\left(\\sum_{t=0}^{T-1} a_t\\right)^2, \\qquad a_t^* = -\\frac{1}{\\lambda_f}\\left(\\frac{\\partial \\mathcal{P}}{\\partial a_t}\\right)^T \\lambda_{t+1}",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-012-bridge-3",
      slideId: "bridge-012-op",
      title: "Dyadic Tree Complexity & Observation-Space Rollout Training",
      category: "architecture",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2019pdecontrol] bisect a $T$-step fluid horizon recursively via a dyadic tree: `OP` predicts midpoint $u_{T/2}^*$ from $(u_0, u_T^*)$ and recursively splits sub-intervals across $2^L - 1$ planner calls, while `CFE` executes $2^{L-1}$ short differentiable control legs of length $T / 2^{L-1}$. Training `OP` jointly with `CFE` rollouts ensures predicted midpoints lie on the dynamically reachable PDE manifold rather than naive linear interpolations that violate fluid conservation laws.",
      formula: "u^*_{t_m} = \\operatorname{OP}\\!\\left(u_{t_a},\\; u^*_{t_b},\\; \\frac{t_b - t_a}{T}\\right), \\qquad t_m = \\frac{t_a + t_b}{2}",
      citations: ["holl2019pdecontrol"]
    },
    {
      id: "dd-012-step-3",
      slideId: "step-3-op-subgoals",
      title: "Escaping Zero-Gradient Obstacle Shadows With Hierarchical OP + CFE",
      category: "architecture",
      markdown:
        "On 2D incompressible smoke-steering tasks with barriers, Holl et al. [@holl2019pdecontrol] showed why monolithic end-to-end shooting fails: when fluid gets pinned behind an obstacle, local sensitivities $\\partial u_T / \\partial a_t$ vanish or point into the wall, trapping gradient descent in zero-gradient shadow basins. Hierarchical `OP + CFE` achieves over `94%` target accuracy across `16`-step and `32`-step horizons because `OP` places reachable waypoints around the barrier so every short `CFE` sub-problem stays locally well-conditioned.",
      formula: "\\text{Sub-goal depth } L \\implies \\text{Segments} = 2^{L-1}, \\quad \\text{Max adjoint length} = \\frac{T}{2^{L-1}}",
      citations: ["holl2019pdecontrol"]
    },
    {
      id: "dd-012-bridge-4",
      slideId: "bridge-012-sbptt",
      title: "Lyapunov Amplification & Orbit vs. Statistical Sensitivity Divergence",
      category: "theory",
      markdown:
        "In a chaotic PDE with maximal Lyapunov exponent $\\Lambda > 0$, step Jacobians amplify tangent vectors on average by $\\rho_{\\max} \\approx e^{\\Lambda \\Delta t} > 1$ [@schnell2024sbptt]. Backpropagating through $T - t$ steps amplifies early-time gradients as $e^{\\Lambda(T - t)\\Delta t}$, destabilizing SGD even while forward trajectories remain bounded on the attractor. A deep mathematical subtlety is that differentiating one finite-time chaotic orbit computes sensitivity of that fragile trajectory, which diverges exponentially from the smooth sensitivity of long-time statistical averages (requiring shadowing or truncated windows).",
      formula: "\\left\\|\\frac{\\partial u_T}{\\partial u_t}\\right\\| = \\left\\|\\prod_{j=t}^{T-1} J_j\\right\\| \\sim e^{\\Lambda (T - t)\\Delta t} = \\rho_{\\max}^{\\,T-t}",
      citations: ["schnell2024sbptt"]
    },
    {
      id: "dd-012-step-4",
      slideId: "step-4-chaos-sbptt",
      title: "SBPTT Window Scaling & Lyapunov Predictability Time Tradeoff",
      category: "systems",
      markdown:
        "Schnell and Thuerey [@schnell2024sbptt] bound exploding adjoints on chaotic flows by combining short backward truncation windows with adaptive norm rescaling $\\gamma_t$ (`SBPTT`). Choosing window length $W$ exposes a clean bias-variance tradeoff: capping $W \\lesssim 1 / (\\Lambda \\Delta t)$ keeps variance bounded near $O(e^{\\Lambda W \\Delta t}) = O(1)$ while sacrificing exact credit beyond one Lyapunov predictability time, outperforming both exploding raw `BPTT` and sample-hungry `PPO` on turbulent PDE control [@holl2019pdecontrol; @schulman2017ppo].",
      formula: "\\tilde{\\lambda}_t = \\gamma_t\\, J_t^T \\tilde{\\lambda}_{t+1}, \\qquad \\gamma_t = \\min\\!\\left(1,\\; \\frac{c_{\\max}}{\\|J_t^T \\tilde{\\lambda}_{t+1}\\| + \\varepsilon}\\right)",
      citations: ["schnell2024sbptt", "holl2019pdecontrol", "schulman2017ppo"]
    }
  ],
  initSim(params): Lab012Sim {
    const sim: Lab012Sim = {
      inspectStep: 16,
      res: evaluatePpoVsDpControl({ effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 }),
      lastKey: ""
    };
    ensureSim012(sim, params);
    return sim;
  },
  getHud(sim, params): HudMetric[] {
    ensureSim012(sim, params);
    return [
      { label: "DP Term. Err", value: sim.res.dpTerminalErr.toFixed(3), tone: "green" },
      { label: "PPO Term. Err", value: sim.res.ppoTerminalErr.toFixed(3), tone: sim.res.ppoTerminalErr < 0.3 ? "blue" : "orange" },
      { label: "DP Effort", value: sim.res.dpEffort.toFixed(3), tone: "ink" },
      { label: "Peak BPTT", value: Math.max(...sim.res.dpGradNorms).toFixed(1), tone: Math.max(...sim.res.dpGradNorms) > 4 ? "red" : "green" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = String(state.canvasStage ?? "compare");
    const panels = computeResponsiveTwoPanels(safe, true, stage !== "setup", {
      pad: 14,
      gap: 12,
      leftFrac: 0.54
    });
    const isCompactH = panels.left.h < 148;
    const isNarrowW = panels.left.w < 460;
    const hdrH = isCompactH ? 22 : isNarrowW ? 38 : 34;
    const pad = isCompactH || isNarrowW ? 10 : 12;
    const inner = {
      x: panels.left.x + pad,
      y: panels.left.y + hdrH,
      w: Math.max(20, panels.left.w - pad * 2),
      h: Math.max(20, panels.left.h - hdrH - pad)
    };
    const narrow = inner.w < 350;
    const padL = narrow ? 28 : 34;
    const frac = clamp(state.sim.inspectStep / Math.max(1, state.sim.res.tSteps), 0, 1);
    return [
      {
        id: "step-scrub",
        x: inner.x + padL + frac * Math.max(40, inner.w - padL - 10),
        y: inner.y + inner.h - 24 - 10,
        radius: 10,
        label: `t=${state.sim.inspectStep}`
      }
    ];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab012Sim) {
    if (handleId === "step-scrub") {
      const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });
      const padL = panels.left.w < 370 ? 38 : 46;
      const inner = { x: panels.left.x + padL, w: Math.max(40, panels.left.w - padL - 22) };
      const frac = clamp((ctx.x - inner.x) / inner.w, 0, 1);
      sim.inspectStep = Math.round(frac * sim.res.tSteps);
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab012Sim>) {
    ensureSim012(state.sim, state.params);
    const stage = String(state.canvasStage ?? "compare");
    const panels = computeResponsiveTwoPanels(safe, true, stage !== "setup", {
      pad: 14,
      gap: 12,
      leftFrac: 0.54
    });
    const showMethod = String(state.params.method ?? "both");
    drawWaveformPanel(ctx, toSafeRect(panels.left, safe), state.sim.res, showMethod, state.sim.inspectStep, stage);
    if (stage !== "setup") {
      const ppoBudget = Math.round(clamp(Number(state.params.ppoBudget ?? 96), 48, 456));
      drawConvergenceOrGradPanel(ctx, toSafeRect(panels.right, safe), state.sim.res, stage, showMethod, ppoBudget);
    }
    const isCompactH = panels.left.h < 148;
    const isNarrowW = panels.left.w < 460;
    const hdrH = isCompactH ? 22 : isNarrowW ? 38 : 34;
    const pad = isCompactH || isNarrowW ? 10 : 12;
    const leftBounds = {
      x: panels.left.x + pad,
      y: panels.left.y + hdrH,
      w: Math.max(20, panels.left.w - pad * 2),
      h: Math.max(20, panels.left.h - hdrH - pad)
    };
    for (const h of this.getHandles?.(safe, state) ?? []) {
      drawDragHandle(ctx, h, {
        active: state.activeHandle === h.id,
        hovered: state.hoveredHandle === h.id,
        accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue,
        bounds: leftBounds
      });
    }
    if (panels.left.h >= 240 && panels.left.w >= 340) {
      drawBadge(
        ctx,
        "Drag dot inside frame to scrub t = 0..16",
        panels.left.x + panels.left.w * 0.5,
        panels.left.y + panels.left.h - 46,
        PALETTE.blue,
        { bounds: leftBounds }
      );
    }
  },
  Inspector: Lab012Inspector
};
