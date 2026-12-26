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
      id: "intro-1-wave-steering",
      kicker: "Optimal PDE Control",
      title: "Pushing a Fluid Wave Into a New Shape",
      body: "Imagine guiding a puff of dye across a closed water tank using tiny underwater jets so that `16` moments later the dye matches a desired silhouette while spending as little pump energy as possible. That is an **optimal PDE control** problem. On screen right now, the faint dotted gray bump is the starting 1D Burgers wave $u_0$ across a tank pinned still at $x = -1$ and $x = +1$, where taller parts naturally steepen forward (**advection**) while friction smooths sharp peaks (**diffusion**).\n\nThe dashed black curve is the target shape $u^*$ we want to match at final step $t = 16$, shifted rightward with a negative dip. The tank is split into $N = 32$ spatial cells, and each cell has its own jet force $a_{t,i}$ at every time step, giving $32 \\times 16 = 512$ continuous control knobs coupled across space and time. Drag the bottom $t = 0\\text{..}16$ scrub dot anytime to replay frames. Next, we ask how a black-box reinforcement learning agent tries to tune all those jets without knowing the fluid equations.",
      callout: "$32$ spatial actuators $\\times 16$ steps $= 512$ continuous control knobs coupled by fluid advection and diffusion.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "setup",
      hudIndices: [0, 2],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-ppo-variance",
      kicker: "Model-Free RL",
      title: "Black-Box PPO Explores Blindly Without Derivatives",
      body: "Slide 1 framed our `512`-knob fluid steering puzzle. What if the fluid simulator is a closed legacy binary whose internal math you cannot differentiate? **Model-free Reinforcement Learning** (**RL**) solves that problem by treating the physics engine as an opaque black box. Here we run **Proximal Policy Optimization** (**PPO-clip**): to keep exploration tractable, the agent compresses control into a compact `6`-mode spatial basis, tries random Gaussian nudges over a full `16`-step episode, and receives just **one scalar score** measuring final match and energy spent.\n\nTo avoid destructive jumps from one lucky rollout, PPO estimates each action's credit using **Generalized Advantage Estimation** (**GAE**) and clips the policy probability ratio $r_t = \\pi_{\\text{new}} / \\pi_{\\text{old}}$ inside $[1 - \\epsilon,\\; 1 + \\epsilon]$. Look at the right convergence chart (**Terminal Error vs. Optimization Step**): orange `PPO` drops slowly and noisily because one single scalar grade must guess how every jet helped or hurt. Next, we contrast that blind search against exact solver derivatives.",
      callout: "Model-free RL works even on non-differentiable black-box engines, yet demands many rollouts to search continuous action spaces.",
      presetPatch: { method: "ppo", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-dp-adjoint",
      kicker: "Exact Adjoint Gradients",
      title: "Differentiable Physics Tells Every Cell How to Push",
      body: "Slide 2 showed why black-box PPO climbs slowly: guessing among `512` continuous pushes from one scalar end-of-episode grade produces high Monte Carlo variance. Now open the simulator up using **Differentiable Physics** (**DP**), building straight on the reverse-mode VJP machinery from Lab `0.10`. Instead of one shared report card for the whole episode, running **exact discrete reverse-mode adjoints** backward through the `16` Burgers steps hands every single cell-step $(t, i)$ its own exact sensitivity $\\partial J / \\partial a_{t,i}$ in one backward sweep!\n\nLook at both panels on screen right now. On the left waveform, green `DP` hugs the dashed black target $u^*$ closely while orange `PPO` lags behind. On the right convergence curve, green `DP` plunges smoothly toward near-zero terminal error in a handful of iterations while spending far less wasted jet energy than random trial-and-error. Yet exact gradients are not invincible forever: next, we examine the exact chaotic regime where long backward chains break.",
      callout: "One reverse-mode adjoint pass computes all $512$ exact partial derivatives $\\partial J / \\partial a_{t,i}$ simultaneously.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [0, 1, 2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-chaos-sbptt",
      kicker: "Long-Horizon Tradeoff",
      title: "When Long Backpropagation Through Time Explodes",
      body: "Slides 2 and 3 showed how dramatically exact adjoints outperform black-box RL on smooth horizons. In real engineering, however, every tool has a breaking point. When nonlinear fluid motion becomes steep or chaotic, multiplying step-to-step Jacobians backward across `16` or more steps via **Backpropagation Through Time** (**BPTT**) can amplify tiny sensitivities exponentially, just like the butterfly effect in weather forecasting!\n\nOver the next four interactive steps, you will map this honest engineering tradeoff from end to end. First, you will expand PPO's episode budget to measure the sample-efficiency gap against DP. Second, you will raise actuator energy penalty $\\lambda_f$ to balance target accuracy against pump power. Third, you will shorten long control horizons into smooth waypoints using an **Objective Planner** (**OP**) and **Control Force Estimator** (**CFE**). Finally, you will push the wave into chaos to watch raw `BPTT` explode and see how windowed **Stabilized BPTT** (**SBPTT**) restores bounded gradients.",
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
      body: "On screen right now, green **DP** uses exact reverse-mode adjoints across all `512` cell-step forces $a_{t,i}$, whereas orange **PPO** explores a reduced `6`-mode spatial policy using only a tiny starting budget of scalar-scored episodes. Notice how short the orange convergence curve on the right is compared to the full axis, and how far the orange waveform sits from the dashed black target $u^*$.\n\nGive the black-box RL agent a substantial multi-hundred-episode exploration budget so its convergence curve extends well past the midpoint of the horizontal axis, and drag the bottom $t = 0\\text{..}16$ scrub dot to inspect how both waves evolve frame by frame. Watch how slowly Monte Carlo exploration narrows the accuracy gap even with hundreds of extra simulator rollouts.",
      tryPrompt: "Give PPO a large multi-hundred-episode exploration budget to test how slowly black-box RL catches up to DP, and scrub the timeline to inspect the wave evolution.",
      presetPatch: { method: "both", ppoBudget: 72, effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 1],
      visibleControls: ["ppoBudget", "method"],
      goal: {
        prompt: "Expand PPO's exploration budget well past the halfway mark of the rollout axis to compare high-budget RL against exact DP.",
        hint: "Slide PPO Rollout Budget well past 228 episodes on the convergence chart and compare the orange and green terminal error pills.",
        check: (_sim, p) => Number(p.ppoBudget) >= 288,
        progressText: (_sim, p) => `Budget = ${Math.round(Number(p.ppoBudget))} eps`
      },
      microCheck: {
        question:
          "Why does black-box PPO-clip require hundreds of rollouts on this 32-cell wave task even after compressing the action space from `512` knobs down to a `6`-mode spatial basis?",
        options: [
          "PPO cannot apply negative forces to push fluid velocity below zero.",
          "PPO observes only a scalar episode reward and must estimate ascent directions from noisy random action perturbations, whereas DP gets exact gradients for every actuator in one pass.",
          "PPO ignores the final wave target $u^*$ whenever viscosity is nonzero.",
          "PPO must factor a $512\\times 512$ singular value decomposition at every time step."
        ],
        correctIndex: 1,
        hint: "Contrast the information content of one scalar score per rollout against `512` analytic partial derivatives per backward pass.",
        explanation:
          "Model-free policy gradients infer which direction improves reward purely from stochastic perturbations weighted by scalar advantage. Differentiable physics backpropagates straight through the Burgers equations to deliver noise-free analytic credit to every cell and time step at once."
      },
      whyExplanation:
        "You just quantified the sample-efficiency gap between zero-order black-box RL and first-order differentiable physics. Even when PPO reduces its search space to `6` spatial modes, estimating ascent directions from noisy scalar episode returns shrinks variance only as $1/\\sqrt{N_{\\text{eps}}}$, requiring hundreds of rollouts where exact reverse-mode adjoints lock onto $u^*$ in a handful of iterations.",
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
      body: "In Step 1, jet energy was practically free, so the controller could fire aggressive forces at every cell to trace every sharp corner of $u^*$. Real pumps, thrusters, and robotic motors have strict power limits, so optimal control adds a quadratic **actuator effort penalty** $\\frac{\\lambda_f}{2} \\sum_{t} \\|a_t\\|_2^2$ directly to the terminal tracking error. The scalar **Force Penalty** $\\lambda_f$ sets the price of energy relative to target accuracy.\n\nPush the controller into a high-efficiency regime where actuator power carries significant weight in the objective. Watch both the green `DP` waveform on the left and the **Control Energy Cost** readout inside the **Live Inspector** on the right: notice how the controller smoothly trades a modest drop in sharp peak height for a dramatic reduction in total thruster energy.",
      tryPrompt: "Enter the high-efficiency energy regime by making actuator effort costly, then inspect how the green waveform and Live Inspector energy readout respond.",
      presetPatch: { method: "dp", effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 2],
      visibleControls: ["effortWeight", "method"],
      showInspectorInGuided: true,
      goal: {
        prompt: "Shift into the energy-constrained control regime where significant force regularization smooths actuation and lowers DP effort.",
        hint: "Raise Force Penalty toward the upper half of its slider range and watch DP Effort drop in the HUD and Live Inspector.",
        check: (_sim, p) => Number(p.effortWeight) >= 0.02,
        progressText: (_sim, p) => `λ_f = ${Number(p.effortWeight).toFixed(4)}`
      },
      whyExplanation:
        "You just moved along the classic **Pareto frontier** of optimal control between tracking precision and energy consumption. Because actuator force enters quadratically as $\\frac{\\lambda_f}{2}\\|a_t\\|_2^2$, heavy spikes are penalized four times harder when doubled; raising $\\lambda_f$ smoothly spreads gentler forces across the whole `16`-step horizon while keeping the bulk wave aligned with $u^*$.",
      takeaway: "Optimal control always balances terminal tracking fidelity against quadratic actuator energy inside a unified differentiable objective.",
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
          body: "Steps 1 and 2 ran one single `16`-step differentiable optimization from $t = 0$ straight to $t = 16$. On longer or strongly nonlinear fluid horizons, pushing gradients through dozens of coupled advection steps at once becomes badly conditioned and traps gradient descent in poor local minima.\n\nTo break that long-horizon wall, hierarchical differentiable control splits the job between two cooperating modules. First, an **Objective Planner** (**OP**) sketches intermediate checkpoint wave shapes along the timeline (drawn as faint purple dashed curves at midpoints like $t = 4, 8, 12$). Second, a **Control Force Estimator** (**CFE**) runs short, well-conditioned adjoint control solves from one checkpoint to the next. That keeps every backward gradient chain short while still steering smoothly toward the final target $u^*$.",
          callout: "Faint purple dashed curves show intermediate OP checkpoint waves subdividing the `16`-step trajectory.",
          presetPatch: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 },
          canvasStage: "compare",
          hudIndices: [0, 2],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, **OP+CFE** is selected with only `1` single unsplit segment, meaning the controller still has to propagate gradients across the entire `16`-step nonlinear wave in one monolithic shot. That leaves zero intermediate waypoints to guide the fluid across the domain.\n\nSubdivide the `16`-step control problem into a fine multi-stage hierarchy of intermediate checkpoint waves so that multiple faint purple dashed sub-goals appear across the plot and shorten every local `CFE` adjoint leg. Scrub the timeline dot afterward to watch the solid purple controlled wave step smoothly from one intermediate checkpoint to the next until it reaches $u^*$.",
      tryPrompt: "Partition the 16-step trajectory into a multi-stage OP+CFE waypoint hierarchy so short local adjoint legs guide the wave smoothly to u*.",
      presetPatch: { method: "op", subgoalLevels: 1, effortWeight: 0.025, chaosGain: 1.2 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 2],
      visibleControls: ["method", "subgoalLevels"],
      goal: {
        prompt: "Build a multi-stage OP+CFE hierarchy with multiple intermediate checkpoint waves subdividing the horizon.",
        hint: "Keep OP+CFE active and raise OP Sub-Goal Splits into the upper half of the slider so several purple dashed waypoint waves appear.",
        check: (_sim, p) => String(p.method) === "op" && Number(p.subgoalLevels) >= 3,
        progressText: (_sim, p) => `Mode=${String(p.method)}, Splits=${Math.round(Number(p.subgoalLevels))}`
      },
      whyExplanation:
        "Splitting a `16`-step nonlinear Burgers control task into three or four sub-goal intervals cuts each local adjoint chain depth proportionally. Because `OP` predicts physically reachable intermediate waves while `CFE` solves short, smooth local transitions, backward gradients stay well-conditioned and avoid the local traps of monolithic long-horizon optimization.",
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
          body: "Now switch the right panel to inspect what happens *inside* the backward gradient pass when fluid dynamics turn strongly nonlinear or chaotic. Read the right **Backward Gradient Norm** chart ($\\log_{10}\\|\\partial J / \\partial a_t\\|$) from **right to left**, moving backward in time from the terminal error at $t = 16$. Reaching late step $t = 15$ (right edge) multiplies by just `1` step Jacobian; reaching early step $t = 0$ (left edge) multiplies by **`16` step Jacobians chained together**!\n\nWhen convective nonlinearity pushes the maximum step stretch factor (spectral radius) $\\rho_{\\max} > 1$, the chained product grows exponentially like $\\rho_{\\max}^{T - t}$, making the red raw **BPTT** curve shoot upward on the left. **Stabilized Backpropagation Through Time** (**SBPTT**, green dashed) cuts and rescales backward gradient windows so gradient norms stay safely bounded, trading long-range credit bias for clean, non-exploding updates. Note that this right chart compares raw `BPTT` vs `SBPTT` directly, independent of the purple `OP` waveform on the left.",
          callout: "Watch the left edge near $t = 0$: `16` chained Jacobians turn even modest chaos ($\\rho_{\\max} > 1$) into exponential gradient spikes.",
          presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 2.5, effortWeight: 0.025 },
          canvasStage: "grad",
          hudIndices: [3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, convective nonlinearity is mild, so both red raw **BPTT** and green dashed **SBPTT** remain well-behaved across the entire timeline. In turbulent fluids, contact-rich robotics, and chaotic weather models, however, local Jacobians routinely stretch perturbations by more than `1` per step.\n\nDrive the fluid into the strongly chaotic convective regime until the red raw `BPTT` gradient norm explodes violently near early time $t = 0$ on the right logarithmic chart while green dashed `SBPTT` stays cleanly bounded. Compare the two curves to appreciate the core bias-variance tradeoff of differentiable physics: raw BPTT gives exact unbiased gradients that explode under chaos, whereas SBPTT, OP sub-goals, or stochastic RL trade exact long-range sensitivity for stability.",
      tryPrompt: "Push the fluid into the strongly chaotic regime so raw BPTT gradient norms spike exponentially toward t = 0 while truncated SBPTT stays bounded.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 1.1, effortWeight: 0.025 },
      canvasStage: "grad",
      focusHandles: ["step-scrub"],
      hudIndices: [3],
      visibleControls: ["chaosGain", "subgoalLevels"],
      goal: {
        prompt: "Enter the chaotic convective regime where raw BPTT gradients explode near $t = 0$ above bounded SBPTT.",
        hint: "Increase Nonlinearity / Chaos toward the upper end of its range and watch the red BPTT curve climb sharply on the left edge of the log-scale gradient chart.",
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
        "You just observed Lyapunov-style gradient explosion inside a differentiable simulator. When strong nonlinear advection pushes step-to-step Jacobian stretch $\\rho_{\\max} > 1$, multiplying `16` Jacobians backward from $t = 16$ to $t = 0$ amplifies norms exponentially as $\\rho_{\\max}^{16}$. Truncating and rescaling backward windows with `SBPTT` caps gradient variance at the honest tradeoff of shortening how far backward credit travels.",
      takeaway: "On chaotic or discontinuous systems, raw long-horizon BPTT explodes; SBPTT truncation, OP sub-goals, or stochastic RL restore stable learning.",
      formalization: {
        label: "Truncated Gradient Horizon (SBPTT)",
        formula: "\\left\\|\\prod_{j=t}^{T} J_j\\right\\| \\sim \\rho_{\\max}^{\\,T - t}",
        note: "When spectral radius $\\rho_{\\max} > 1$, unrolled adjoint gradients explode exponentially backward in time.",
        citations: ["schnell2024sbptt", "holl2019pdecontrol"]
      },
      microCheck: {
        question: "When should an engineer favor PPO-style RL or truncated `SBPTT` over raw unrolled `BPTT` across 16+ simulation steps?",
        options: [
          "Whenever the fluid is linear, smooth, and has a small spectral radius $\\rho_{\\max} < 1$.",
          "When the simulator is a non-differentiable black box, contains discontinuous contact cliffs, or has chaotic Jacobians whose long product explodes.",
          "Whenever exact discrete reverse-mode adjoints produce zero gradient variance.",
          "Only when the spatial mesh has fewer than four grid cells."
        ],
        correctIndex: 1,
        hint: "Think about what happens to a chain of multiplied Jacobians when derivatives do not exist, jump discontinuously, or amplify past `1` every step.",
        explanation:
          "Raw `BPTT` excels on smooth differentiable horizons, but cannot differentiate opaque black-box engines and suffers exponential explosion on chaotic dynamics ($\\rho_{\\max} > 1$). Windowed `SBPTT`, hierarchical sub-goals, or stochastic RL handle those regimes safely."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab012-q1",
      title: "Why PPO Needs More Samples",
      question: "Why does black-box `PPO-clip` converge much more slowly than Differentiable Physics (`DP`) on 32-cell Burgers wave control?",
      options: [
        "PPO cannot output negative control forces in continuous action spaces.",
        "PPO receives only a scalar episode reward and must estimate high-dimensional ascent directions via random exploration, whereas DP computes exact sensitivities for every actuator.",
        "PPO ignores terminal target mismatch whenever actuator energy is penalized.",
        "PPO requires factoring a $512\\times 512$ singular value decomposition at every step."
      ],
      correctIndex: 1,
      hint: "Compare one scalar grade per rollout against `512` exact partial derivatives per backward adjoint pass.",
      explanation:
        "Model-free policy gradients learn by perturbing actions randomly and weighting them by scalar advantage, incurring high Monte Carlo variance across coupled actuators. DP differentiates straight through the solver to deliver exact sensitivities simultaneously.",
      presetPatch: { method: "both", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [0, 1]
    },
    {
      id: "lab012-q2",
      title: "Role of PPO Clipping",
      question: "What failure mode does the $\\operatorname{clip}(r_t,\\; 1 - \\epsilon,\\; 1 + \\epsilon)$ term prevent inside `PPO-clip`?",
      options: [
        "It prevents the probability ratio between new and old policies from taking destructively large update steps from one noisy rollout batch.",
        "It caps the physical fluid velocity $u$ below the speed of sound.",
        "It enforces exact Dirichlet zero boundary walls at $x = \\pm 1$.",
        "It truncates small Jacobian singular values below $\\tau$."
      ],
      correctIndex: 0,
      hint: "Recall that $r_t = \\pi_\\theta(a_t \\mid s_t) / \\pi_{\\text{old}}(a_t \\mid s_t)$ measures how much the action probability changed.",
      explanation:
        "Clipping $r_t$ creates a conservative trust region around the policy that gathered the rollout data, stopping one lucky or high-variance batch from over-updating weights and collapsing control performance.",
      presetPatch: { method: "ppo", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [1]
    },
    {
      id: "lab012-q3",
      title: "Role of OP vs. CFE",
      question: "In hierarchical differentiable PDE control (`OP + CFE`), what are the separate responsibilities of the two modules?",
      options: [
        "OP solves the linear Poisson pressure equation while CFE builds the spatial mesh.",
        "OP removes wall boundary conditions while CFE adds Gaussian exploration noise.",
        "OP predicts intermediate sub-goal waypoint states across time while CFE computes local step-by-step control forces reaching each waypoint.",
        "OP trains with PPO-clip while CFE trains with k-means clustering."
      ],
      correctIndex: 2,
      hint: "Match each acronym to its job: Objective Planner (`OP`) versus Control Force Estimator (`CFE`).",
      explanation:
        "Separating high-level intermediate state planning (`OP`) from short-horizon local force estimation (`CFE`) keeps each backward adjoint chain short and well-conditioned across long trajectories.",
      presetPatch: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 },
      canvasStage: "compare",
      hudIndices: [0, 2]
    },
    {
      id: "lab012-q4",
      title: "Effect of Increasing Force Penalty",
      question: "Raising the quadratic actuator penalty $\\lambda_f$ inside $J(a) = \\frac{1}{2}\\|u_T - u^*\\|_2^2 + \\frac{\\lambda_f}{2}\\sum \\|a_t\\|_2^2$ drives an optimal controller toward which behavior?",
      options: [
        "Firing one huge actuator spike on the very last time step $t = 15$.",
        "Turning off physical fluid viscosity $\\nu$ inside the Burgers PDE.",
        "Disabling reverse-mode adjoints and switching to random search.",
        "Spreading gentler, smoother forces across time to slash total energy cost at the expense of slightly higher terminal mismatch."
      ],
      correctIndex: 3,
      hint: "Because forces enter quadratically as $\\|a_t\\|_2^2$, doubling a spike multiplies its penalty by four.",
      explanation:
        "Quadratic force regularization heavily penalizes sharp control spikes, encouraging smoother, lower-energy actuation spread across the whole horizon while accepting a modest rise in terminal tracking error.",
      presetPatch: { method: "dp", effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [0, 2]
    },
    {
      id: "lab012-q5",
      title: "Raw BPTT Under Chaos",
      question: "When strong convective nonlinearity pushes per-step Jacobian stretch $\\rho_{\\max} > 1$, why do raw `BPTT` gradient norms spike largest near $t = 0$ rather than $t = 15$?",
      options: [
        "Because early steps at $t = 0$ sit at the end of the longest backward chain of multiplied Jacobians from the terminal loss at $t = 16$.",
        "Because Dirichlet zero walls only exist at $t = 0$.",
        "Because actuator energy penalty $\\lambda_f$ is charged exclusively at $t = 0$.",
        "Because PPO exploration variance grows linearly forward in time."
      ],
      correctIndex: 0,
      hint: "Count how many step Jacobians multiply together backward from $t = 16$ to reach $t = 0$ versus $t = 15$.",
      explanation:
        "Terminal error at $t = 16$ propagates backward through `16` consecutive Jacobians to reach $t = 0$, versus just `1` Jacobian to reach $t = 15$. Whenever $\\rho_{\\max} > 1$, the product $\\rho_{\\max}^{T - t}$ blows up exponentially toward $t = 0$.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 2.5, effortWeight: 0.025 },
      canvasStage: "grad",
      hudIndices: [3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-012-intro-1",
      slideId: "intro-1-wave-steering",
      title: "Discrete Optimal PDE Control Formulation on 1D Burgers",
      category: "theory",
      markdown:
        "In discrete optimal control of a `32`-cell 1D Burgers fluid over $T = 16$ time steps [@thuerey2021pbdl], the actuator sequence $a = (a_0, \\dots, a_{T-1}) \\in \\mathbb{R}^{T \\times N}$ enters as a body force inside each step $u_{t+1} = \\mathcal{P}(u_t, a_t)$. Because nonlinear advection $u\\partial_x u$ couples every cell across space and time, optimizing all $512$ continuous knobs jointly requires coordinating early pushes with later wave steepening.",
      formula: "\\min_{a_0,\\dots,a_{T-1}} J(a) = \\frac{1}{2}\\|u_T(a) - u^*\\|_2^2 + \\frac{\\lambda_f}{2}\\sum_{t=0}^{T-1}\\|a_t\\|_2^2",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-012-intro-2",
      slideId: "intro-2-ppo-variance",
      title: "PPO-Clip Surrogate Objective & Zero-Order Gradient Variance",
      category: "architecture",
      markdown:
        "Proximal Policy Optimization [@schulman2017ppo] optimizes a stochastic policy $\\pi_\\theta(a_t \\mid s_t)$ without differentiating environment dynamics by weighting log-policy gradients with Generalized Advantage Estimates $A_t$ inside a clipped trust region. In continuous high-dimensional PDE control [@thuerey2021pbdl; @sutton2018rl], policy-gradient variance scales with action dimension and horizon length, forcing practitioners to compress actions into low-dimensional spatial bases and run hundreds of rollouts.",
      formula: "\\nabla_\\theta J(\\theta) = \\mathbb{E}_{\\tau \\sim \\pi_\\theta}\\!\\left[\\sum_{t=0}^{T-1} \\nabla_\\theta \\log \\pi_\\theta(a_t \\mid s_t)\\, A_t\\right]",
      citations: ["schulman2017ppo", "thuerey2021pbdl", "sutton2018rl"]
    },
    {
      id: "dd-012-intro-3",
      slideId: "intro-3-dp-adjoint",
      title: "Discrete Reverse-Mode Adjoint Recursion (Pontryagin Backprop)",
      category: "theory",
      markdown:
        "Differentiable Physics computes exact gradients of $J(a)$ in $O(T)$ cost regardless of control dimensionality $N \\times T$ by propagating an adjoint state $\\lambda_t = \\partial J / \\partial u_t$ backward from $\\lambda_T = u_T - u^*$ [@thuerey2021pbdl; @holl2019pdecontrol]. Each backward step evaluates one Vector-Jacobian Product through the Burgers stepper, simultaneously yielding $\\partial J / \\partial a_t = \\lambda_{t+1}^T (\\partial \\mathcal{P} / \\partial a_t) + \\lambda_f a_t$ for every cell at zero sampling variance.",
      formula: "\\lambda_t = \\left(\\frac{\\partial \\mathcal{P}}{\\partial u_t}\\right)^T \\lambda_{t+1}, \\qquad \\frac{\\partial J}{\\partial a_t} = \\left(\\frac{\\partial \\mathcal{P}}{\\partial a_t}\\right)^T \\lambda_{t+1} + \\lambda_f a_t",
      citations: ["thuerey2021pbdl", "holl2019pdecontrol"]
    },
    {
      id: "dd-012-intro-4",
      slideId: "intro-4-chaos-sbptt",
      title: "Smooth vs Chaotic Regimes: Choosing DP, OP+CFE, SBPTT, or RL",
      category: "systems",
      markdown:
        "No single optimizer wins every physical control regime [@thuerey2021pbdl; @schnell2024sbptt]. On smooth differentiable horizons with bounded Jacobians, direct adjoints dominate sample efficiency by orders of magnitude. When horizons lengthen, hierarchical `OP + CFE` [@holl2019pdecontrol] breaks sensitivity chains; when chaos amplifies Jacobians, `SBPTT` [@schnell2024sbptt] bounds gradient norms; and when dynamics are opaque or non-differentiable, `PPO` [@schulman2017ppo] remains universally applicable.",
      formula: "\\text{Regime Guide: } \\rho_{\\max} \\le 1 \\Rightarrow \\text{DP / OP+CFE}, \\quad \\rho_{\\max} > 1 \\Rightarrow \\text{SBPTT / RL}",
      citations: ["thuerey2021pbdl", "holl2019pdecontrol", "schnell2024sbptt", "schulman2017ppo"]
    },
    {
      id: "dd-012-step-1",
      slideId: "step-1-dp-vs-ppo",
      title: "Thuerey et al. Burgers RL vs. DP Benchmark Numbers",
      category: "theory",
      markdown:
        "In the Physics-based Deep Learning reinforcement learning benchmark [@thuerey2021pbdl], model-free `PPO-clip` across `10` vectorized Burgers environments ($N = 32$, $\\nu = 0.003$, $\\Delta t = 0.03$) requires hundreds of rollout batches to discover noisy controls even with a compact policy basis. Exact differentiable physics gradients converge far faster with smoother, lower-energy trajectories because analytic Jacobians eliminate Monte Carlo credit-assignment noise [@schulman2017ppo].",
      formula: "\\mathrm{Var}(\\hat{g}_{\\text{PPO}}) \\propto \\frac{d_{\\text{act}} T}{N_{\\text{eps}}} \\gg \\mathrm{Var}(g_{\\text{DP}}) = 0",
      citations: ["thuerey2021pbdl", "schulman2017ppo"]
    },
    {
      id: "dd-012-step-2",
      slideId: "step-2-effort-tradeoff",
      title: "Quadratic Effort Regularization & LQR-Style Smoothness",
      category: "theory",
      markdown:
        "In classical optimal control and differentiable PDE control [@thuerey2021pbdl], adding $\\frac{\\lambda_f}{2}\\sum_t \\|a_t\\|_2^2$ enforces strict convexity in the control variables and yields the optimality condition $a_t^* = -\\frac{1}{\\lambda_f}(\\partial \\mathcal{P}/\\partial a_t)^T \\lambda_{t+1}$. As $\\lambda_f$ grows, optimal actuation automatically shrinks in peak amplitude and spreads smoothly across early time steps to exploit passive fluid advection.",
      formula: "\\frac{\\partial J}{\\partial a_t} = 0 \\implies a_t^* = -\\frac{1}{\\lambda_f}\\left(\\frac{\\partial \\mathcal{P}}{\\partial a_t}\\right)^T \\lambda_{t+1}",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-012-bridge-3",
      slideId: "bridge-012-op",
      title: "Dyadic Predictor-Corrector Architecture (OP + CFE)",
      category: "architecture",
      markdown:
        "Holl, Koltun, and Thuerey [@holl2019pdecontrol] decompose $T$-step fluid control recursively using a dyadic tree. The Objective Planner (`OP`) predicts the midpoint state $u_{T/2}^*$ conditioned on $(u_0, u_T^*)$, then recursively bisects each half into quarter-points, while the Control Force Estimator (`CFE`) executes short differentiable pushes between consecutive waypoints. This reduces effective gradient chain length from $T$ to $T / 2^L$.",
      formula: "u^*_{t_m} = \\operatorname{OP}\\!\\left(u_{t_a},\\; u^*_{t_b},\\; \\frac{t_b - t_a}{T}\\right), \\qquad t_m = \\frac{t_a + t_b}{2}",
      citations: ["holl2019pdecontrol"]
    },
    {
      id: "dd-012-step-3",
      slideId: "step-3-op-subgoals",
      title: "Long-Horizon Smoke Control Results with Hierarchical OP + CFE",
      category: "architecture",
      markdown:
        "Across 2D incompressible smoke-steering tasks with obstacles, Holl et al. [@holl2019pdecontrol] showed that monolithic end-to-end shooting frequently gets stuck behind barriers, whereas hierarchical `OP + CFE` reaches over `94%` marker placement accuracy across `16`-step and `32`-step horizons. Subdividing the trajectory lets `OP` route around nonlinear bottlenecks before `CFE` computes fine-grained local forces.",
      formula: "\\text{Sub-goal depth } L \\implies \\text{Segments} = 2^{L-1}, \\quad \\text{Max adjoint length} = \\frac{T}{2^{L-1}}",
      citations: ["holl2019pdecontrol"]
    },
    {
      id: "dd-012-bridge-4",
      slideId: "bridge-012-sbptt",
      title: "Lyapunov Amplification of Chained Jacobians in Raw BPTT",
      category: "theory",
      markdown:
        "In a nonlinear chaotic PDE with positive maximal Lyapunov exponent $\\Lambda > 0$, step Jacobians amplify tangent vectors on average by $\\rho_{\\max} \\approx e^{\\Lambda \\Delta t} > 1$ [@schnell2024sbptt]. Backpropagating terminal loss through $T - t$ steps multiplies these Jacobians together, causing exact gradients at early time $t = 0$ to explode as $e^{\\Lambda (T - t)\\Delta t}$ and destabilize stochastic gradient descent even when forward trajectories remain bounded.",
      formula: "\\left\\|\\frac{\\partial u_T}{\\partial u_t}\\right\\| = \\left\\|\\prod_{j=t}^{T-1} J_j\\right\\| \\sim e^{\\Lambda (T - t)\\Delta t} = \\rho_{\\max}^{\\,T-t}",
      citations: ["schnell2024sbptt"]
    },
    {
      id: "dd-012-step-4",
      slideId: "step-4-chaos-sbptt",
      title: "Stabilized BPTT (SBPTT) Windowed Gradient Scaling",
      category: "systems",
      markdown:
        "Schnell and Thuerey [@schnell2024sbptt] stabilize unrolled training on chaotic physics by truncating and adaptively rescaling backward gradient flow across short temporal windows (`SBPTT`). Bounding each backward factor keeps early-time gradient variance finite while retaining exact local physical derivatives inside each window, outperforming both exploding raw `BPTT` and slow black-box `PPO` on turbulent and chaotic flows [@holl2019pdecontrol; @schulman2017ppo].",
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
