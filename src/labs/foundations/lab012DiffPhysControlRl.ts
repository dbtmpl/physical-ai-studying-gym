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
      body: "Imagine guiding a puff of dye across a water tank to match a target silhouette `16` steps later while spending as little jet energy as possible. On screen right now, the faint gray bump is the starting 1D Burgers wave `u₀` (steepening via **advection** and smoothing via **diffusion**), and the dashed black profile is the target wave `u*` (shifted right with a negative dip). Every spatial cell (`N = 32`) carries its own jet force `a_{t,i}` across `16` steps (`32 × 16 = 512` continuous force knobs); drag the bottom `t = 0..16` scrub dot to replay frames.",
      callout: "32 spatial actuators × 16 steps = 512 continuous control knobs coupled by fluid advection and diffusion.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "setup",
      hudIndices: [0, 2],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-ppo-variance",
      kicker: "Model-Free RL",
      title: "Black-Box PPO Explores Blindly Without Derivatives",
      body: "**Proximal Policy Optimization (`PPO-clip`)** treats the fluid simulator as an opaque box: to stay tractable, it explores a compact **`6`-mode** spatial policy basis (instead of `512` raw knobs) with random Gaussian nudges, scores the whole `16`-step rollout with **one scalar grade**, and clips probability ratio `r_t = π_new / π_old` inside `[1−ε, 1+ε]` using Generalized Advantage Estimation (`GAE`). On the right convergence chart, orange `PPO` drops noisily and slowly because one scalar grade must guess how every jet pushed.",
      callout: "RL works even on non-differentiable black-box engines, yet requires many rollouts in high dimensions.",
      presetPatch: { method: "ppo", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-dp-adjoint",
      kicker: "Exact Adjoint Gradients",
      title: "Differentiable Physics Tells Every Cell How to Push",
      body: "Contrast `1` scalar report card for `512` moves against `512` exact report cards: by running **exact discrete reverse-mode adjoints** backward through the Burgers solver, **Differentiable Physics (`DP`)** hands every cell-step `(t, i)` its exact sensitivity `∂J/∂a_{t,i}` in one backward sweep! On the left waveform and right convergence curve, green `DP` locks cleanly onto dashed black `u*` using far less wasted energy than undirected exploration.",
      callout: "One backward adjoint pass computes all 512 exact partial derivatives simultaneously.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      hudIndices: [0, 1, 2],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-chaos-sbptt",
      kicker: "Long-Horizon Tradeoff",
      title: "When Long Backpropagation Through Time Explodes",
      body: "Exact gradients are not a free lunch forever: when nonlinear convective gain turns steep or chaotic, multiplying Jacobians backward across `16` steps via **Backpropagation Through Time (`BPTT`)** can amplify error exponentially! Over Steps 1 to 4, you will compare `DP` against `PPO-clip`, trade tracking accuracy against jet penalty `λ_f`, break long solves into **Objective Planner (`OP`)** sub-goals, and stabilize chaotic gradients with truncated **`SBPTT`**.",
      callout: "Honest engineering tradeoff: exact DP dominates smooth horizons; sub-goals, SBPTT, or RL stabilize chaotic regimes.",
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
      body: "Across `32` spatial cells and `16` time steps (`512` continuous force knobs `a_{t,i}`), green **`DP`** differentiates directly to all `512` knobs, whereas orange **`PPO`** searches a compact **`6`-mode** spatial policy basis using only `72` scalar-scored rollouts. Raise **PPO Rollout Budget** to **`>= 288` episodes** to see how slowly black-box exploration narrows terminal error compared to `DP`, and drag the **`t = 0..16` scrub dot** to replay the wave evolution frame by frame.",
      tryPrompt: "Drag PPO Rollout Budget >= 288 eps and drag the t = 0..16 scrub dot to compare orange PPO against green DP.",
      presetPatch: { method: "both", ppoBudget: 72, effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 1],
      visibleControls: ["ppoBudget", "method"],
      goal: {
        prompt: "Raise PPO Rollout Budget >= 288 episodes",
        check: (_sim, p) => Number(p.ppoBudget) >= 288,
        progressText: (_sim, p) => `Budget = ${Math.round(Number(p.ppoBudget))} eps`
      },
      whyExplanation:
        "Even when PPO compresses 512 cell-step forces into a compact 6-mode spatial policy parameterization, it must still infer ascent directions from noisy scalar rewards. Increasing rollouts lowers Monte Carlo variance gradually, whereas DP computes exact analytic gradients across all 512 knobs from step one.",
      takeaway: "Model-free RL requires orders of magnitude more rollouts than Differentiable Physics whenever exact solver derivatives exist.",
      formalization: {
        label: "PPO-Clip Objective vs. DP Adjoint",
        formula: "L^{\\text{CLIP}}(\\theta) = \\mathbb{E}\\!\\left[\\min(r_t A_t,\\; \\operatorname{clip}(r_t, 1-\\epsilon, 1+\\epsilon) A_t)\\right]",
        note: "Advantage A_t estimates credit stochastically via Generalized Advantage Estimation (GAE) rather than differentiating the PDE.",
        citations: ["schulman2017ppo", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-effort-tradeoff",
      title: "Trade Terminal Accuracy Against Actuator Energy",
      body: "In Step 1, we ignored how hard the fluid jets were pushing. Real pumps and thrusters pay a quadratic energy cost `½ λ_f Σ ||a_{t,i}||²`. Raising **Force Penalty (`λ_f`)** makes jet power expensive: test the hypothesis by raising **`λ_f >= 0.02`** and watching the green `DP` curve sacrifice sharp peak matching to flatten total control effort in the **Live Inspector** energy readout.",
      tryPrompt: "Raise Force Penalty λ_f >= 0.02 and inspect both the waveform and Live Inspector energy readout.",
      presetPatch: { method: "dp", effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 2],
      visibleControls: ["effortWeight", "method"],
      showInspectorInGuided: true,
      goal: {
        prompt: "Increase Force Penalty λ_f >= 0.02",
        check: (_sim, p) => Number(p.effortWeight) >= 0.02,
        progressText: (_sim, p) => `λ_f = ${Number(p.effortWeight).toFixed(4)}`
      },
      whyExplanation:
        "Adding quadratic control regularization balances tracking fidelity against actuator power. Because effort sits directly inside the Burgers objective, DP pushes less hard everywhere without sacrificing smooth shock alignment.",
      takeaway: "Optimal control always balances tracking error against quadratic actuator effort inside the differentiable cost.",
      formalization: {
        label: "Regularized Burgers Control Cost",
        formula: "J(a) = \\tfrac{1}{2}\\|u_T - u^*\\|_2^2 + \\tfrac{\\lambda_f}{2} \\sum_{t=0}^{T-1} \\|a_t\\|_2^2",
        note: "Mirrors the terminal target plus step-wise force penalty in Thuerey et al. (2021) reinforcement learning benchmarks.",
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
          body: "Instead of pushing every gradient across all `16` nonlinear steps at once, **Holl et al. (2020)** split control into two networks: an **Objective Planner (`OP`)** that sketches faint purple dashed intermediate checkpoint waves (`t = 4, 8, 12`), and a **Control Force Estimator (`CFE`)** that steers each short segment cleanly from one checkpoint to the next.",
          callout: "Faint purple dashed curves show intermediate OP checkpoint waves generated along the 16-step horizon.",
          presetPatch: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 },
          canvasStage: "compare",
          hudIndices: [0, 2],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Running one single 16-step Burgers solve forces gradients to travel across all 16 nonlinear steps at once, causing noisy, ill-conditioned long-horizon updates. Hierarchical control splits the job between two modules: **`OP`** (Objective Planner, predicting intermediate checkpoint sub-goal waves across time) and **`CFE`** (Control Force Estimator, running the local adjoint solver on each short leg between checkpoints). Switch to **`OP+CFE`** and raise **OP Sub-Goal Splits** to **`>= 3`** so 3+ faint purple dashed checkpoint waves keep every adjoint leg shorter and smoother.",
      tryPrompt: "Select OP+CFE and increase OP Sub-Goal Splits >= 3.",
      presetPatch: { method: "op", subgoalLevels: 1, effortWeight: 0.025, chaosGain: 1.2 },
      canvasStage: "compare",
      focusHandles: ["step-scrub"],
      hudIndices: [0, 2],
      visibleControls: ["method", "subgoalLevels"],
      goal: {
        prompt: "Enable OP+CFE with >= 3 sub-goal splits",
        check: (_sim, p) => String(p.method) === "op" && Number(p.subgoalLevels) >= 3,
        progressText: (_sim, p) => `Mode=${String(p.method)}, Splits=${Math.round(Number(p.subgoalLevels))}`
      },
      whyExplanation:
        "Splitting a 16-step nonlinear Burgers control task into 3 or 4 intermediate checkpoint waves cuts each adjoint leg's Jacobian chain depth proportionally. Because OP anchors smooth waypoints and CFE only solves short local intervals, backward sensitivities stay far cleaner and better conditioned than one full-horizon rollout.",
      takeaway: "Hierarchical OP + CFE planning shortens differentiable control horizons into well-conditioned segments.",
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
          body: "Read the right gradient-norm plot from **right to left** (backward in time): terminal error starts at `t = 16` and propagates backward via **Backpropagation Through Time (`BPTT`)**. Reaching `t = 15` (right edge) multiplies by just `1` step Jacobian; reaching `t = 0` (left edge) multiplies by **`16` Jacobians in a row**! When nonlinear convective stretch `ρ_max > 1`, red raw `BPTT` explodes exponentially on the left. **Stabilized Backpropagation Through Time (`SBPTT`, green dashed)** truncates and rescales backward windows to keep gradients bounded (trading off long-range credit). Note this right chart compares raw `BPTT` vs `SBPTT` independently of the purple `OP` waveform.",
          callout: "Notice the left side near t = 0: 16 chained Jacobians turn even slight chaos (ρ_max > 1) into huge gradient spikes.",
          presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 2.5, effortWeight: 0.025 },
          canvasStage: "grad",
          hudIndices: [3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "In Step 3, sub-goals broke the forward trip into shorter legs. Now test what happens if you do *not* shorten the backward gradient chain when fluid nonlinearity turns steep. Raise **Nonlinearity / Chaos `>= 2.2`**: read the right chart right-to-left (`t = 15` is `1` Jacobian; `t = 0` on the left is `16` chained Jacobians). Watch red raw **`BPTT`** spike violently at `t = 0` while green dashed **`SBPTT`** stays bounded by truncating backward windows (at the bias/variance tradeoff of shorter long-range credit).",
      tryPrompt: "Raise Nonlinearity / Chaos >= 2.2 to expose raw BPTT blowup near t = 0 vs. bounded SBPTT.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 1.1, effortWeight: 0.025 },
      canvasStage: "grad",
      focusHandles: ["step-scrub"],
      hudIndices: [3],
      visibleControls: ["chaosGain", "subgoalLevels"],
      goal: {
        prompt: "Push Nonlinearity / Chaos >= 2.2 to compare raw BPTT vs. SBPTT",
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
        "Just like chaotic weather sensitivity, multiplying convective Jacobians with spectral stretch ρ_max > 1 across 16 steps blows up gradient magnitude at early time t = 0. Windowed truncation (SBPTT) bounds variance at the cost of shorter long-range credit.",
      takeaway: "On chaotic or discontinuous systems, raw long-horizon BPTT explodes; SBPTT truncation, OP sub-goals, or stochastic RL restore stability.",
      formalization: {
        label: "Truncated Gradient Horizon (SBPTT)",
        formula: "\\left\\|\\prod_{j=t}^{T} J_j\\right\\| \\sim \\rho_{\\max}^{\\,T - t}",
        note: "When spectral radius ρ_max > 1, unrolled gradients explode exponentially backward in time.",
        citations: ["schnell2024sbptt", "holl2019pdecontrol"]
      },
      microCheck: {
        question: "When should an engineer consider PPO-style RL or truncated SBPTT instead of raw unrolled BPTT across 16+ steps?",
        options: [
          "Whenever the fluid has zero viscosity and smooth linear waves.",
          "When the simulator is a non-differentiable black box, contains sharp discontinuous cliffs, or has chaotic Jacobians whose long product explodes.",
          "Whenever exact discrete reverse-mode adjoints produce zero variance.",
          "Only when the spatial grid has fewer than 4 cells."
        ],
        correctIndex: 1,
        hint: "Think about what happens to a chain of multiplied Jacobians when derivatives spike, vanish, or do not exist.",
        explanation:
          "Raw BPTT dominates smooth differentiable horizons, but fails on opaque non-differentiable engines and explodes on strongly nonlinear/chaotic systems (ρ_max > 1). Windowed SBPTT, hierarchical sub-goals, or stochastic RL handle those regimes safely."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab012-q1",
      title: "Why PPO Needs More Samples",
      question: "Why does black-box PPO-clip converge much slower than DP on 32-cell Burgers wave control?",
      options: [
        "PPO cannot output negative control forces.",
        "PPO receives only a scalar reward per rollout and must estimate high-dimensional ascent directions via random exploration.",
        "PPO always ignores terminal distance error.",
        "PPO requires computing a full 512×512 SVD at every time step."
      ],
      correctIndex: 1,
      hint: "Compare one scalar score per episode against 512 exact partial derivatives per backward pass.",
      explanation:
        "Policy-gradient RL explores via random action perturbations weighted by scalar advantage, incurring high variance across 32 × 16 actuators. DP differentiates straight through the solver to get exact sensitivities simultaneously.",
      presetPatch: { method: "both", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [0, 1]
    },
    {
      id: "lab012-q2",
      title: "Role of PPO Clipping",
      question: "What does the clip(r_t, 1 − ε, 1 + ε) term prevent inside PPO-clip?",
      options: [
        "It prevents the probability ratio between new and old policies from making destructively large updates.",
        "It clips the fluid velocity u below Mach 1.",
        "It enforces exact Dirichlet zero walls at x = ±1.",
        "It zeroes out small Jacobian singular values."
      ],
      correctIndex: 0,
      hint: "r_t = π_θ(a|s) / π_old(a|s) measures how much the policy probability shifted.",
      explanation:
        "Clipping r_t keeps each policy update inside a safe trust region around the rollout-collection policy, preventing one lucky or noisy batch from collapsing performance.",
      presetPatch: { method: "ppo", ppoBudget: 96, effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [1]
    },
    {
      id: "lab012-q3",
      title: "Role of OP vs. CFE",
      question: "In Holl et al.'s hierarchical fluid control architecture, what are the separate jobs of OP and CFE?",
      options: [
        "OP runs the Poisson pressure solve while CFE computes the mesh.",
        "OP discards all boundary conditions while CFE adds random noise.",
        "OP predicts intermediate sub-goal states across time while CFE outputs step-by-step control forces reaching each sub-goal.",
        "OP trains with PPO while CFE trains with k-means clustering."
      ],
      correctIndex: 2,
      hint: "Remember OP stands for Objective Planner and CFE stands for Control Force Estimator.",
      explanation:
        "Separating high-level waypoint planning (OP) from local force generation (CFE) cuts adjoint chain lengths into short, manageable segments across long trajectories.",
      presetPatch: { method: "op", subgoalLevels: 4, effortWeight: 0.02, chaosGain: 1.2 },
      canvasStage: "compare",
      hudIndices: [0, 2]
    },
    {
      id: "lab012-q4",
      title: "Effect of Increasing λ_f",
      question: "Raising the quadratic effort penalty λ_f inside J(a) pushes optimal controllers toward which behavior?",
      options: [
        "Applying maximum actuator spikes on the very last time step.",
        "Turning off all viscosity inside the PDE.",
        "Using gentler, smoother forces across time at the expense of slightly higher terminal mismatch.",
        "Disabling the adjoint tape completely."
      ],
      correctIndex: 2,
      hint: "Because effort enters as ½ λ_f Σ ||a_t||², large spikes are penalized quadratically.",
      explanation:
        "Quadratic force regularization spreads actuation smoothly over the horizon and shrinks total energy spent, trading off a modest rise in terminal tracking error.",
      presetPatch: { method: "dp", effortWeight: 0.025, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      hudIndices: [0, 2]
    },
    {
      id: "lab012-q5",
      title: "Raw BPTT Under Chaos",
      question: "When convective nonlinearity pushes Jacobian singular values above 1, why do raw BPTT gradient norms spike largest near t = 0?",
      options: [
        "Because early steps accumulate the longest product of multiplied Jacobians backward from the terminal loss.",
        "Because Dirichlet boundaries sit at t = 0.",
        "Because effort cost is only charged at t = 0.",
        "Because PPO variance grows linearly forward in time."
      ],
      correctIndex: 0,
      hint: "Count how many time-step Jacobians multiply together to reach t = 0 versus t = 15.",
      explanation:
        "Terminal error at t = 16 multiplies backward through 16 Jacobians to reach t = 0, versus 1 Jacobian to reach t = 15. When step amplification exceeds 1, early-time gradients blow up exponentially.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 2.5, effortWeight: 0.025 },
      canvasStage: "grad",
      hudIndices: [3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-012-pbdl-rl",
      title: "Thuerey et al. (2021) Burgers RL vs. DP Benchmark",
      category: "theory",
      markdown:
        "In `reinflearn-code.ipynb` [@thuerey2021pbdl], model-free `PPO-clip` across `10` vectorized Burgers environments (`N = 32`, `ν = 0.003`, `Δt = 0.03`) requires hundreds of rollout batches to discover noisy controls. Exact `PhiFlow` DP gradients converge far faster with smoother, lower-energy trajectories.",
      citations: ["thuerey2021pbdl", "schulman2017ppo"]
    },
    {
      id: "dd-012-holl-control",
      title: "Long-Horizon Fluid Control & SBPTT",
      category: "architecture",
      markdown:
        "Holl et al. [@holl2019pdecontrol] showed hierarchical `OP + CFE` reaches `94%+` marker placement accuracy across 16-step incompressible smoke control. For chaotic rollouts where raw multi-step adjoints explode, Schnell & Thuerey [@schnell2024sbptt] stabilize unrolled training by truncating and scaling backward gradient flow.",
      citations: ["holl2019pdecontrol", "schnell2024sbptt"]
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
