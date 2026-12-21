import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  inspectStep: number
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
  const padL = 34;
  const padR = 12;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const yMin = -0.6;
  const yMax = 1.15;
  const toX = (x: number) => px0 + ((x + 1) * 0.5) * pw;
  const toY = (u: number) => py0 + ((yMax - clamp(u, yMin, yMax)) / (yMax - yMin)) * ph;

  ctx.strokeStyle = PALETTE.line;
  ctx.beginPath();
  ctx.moveTo(px0, toY(0));
  ctx.lineTo(px0 + pw, toY(0));
  ctx.stroke();
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  const plot = (arr: number[], color: string, dash?: number[], w = 2.2) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = w;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(toX(res.xGrid[i]), toY(v)) : ctx.lineTo(toX(res.xGrid[i]), toY(v))));
    ctx.stroke();
    ctx.restore();
  };

  // Ghost initial condition & sub-goals
  plot(res.u0, "#cbd5e1", [3, 3], 1.5);
  if (showMethod === "op") {
    for (const sg of res.subgoalFrames) {
      plot(sg, "rgba(98,80,214,0.35)", [4, 4], 1.3);
    }
  }
  plot(res.uTarget, PALETTE.ink, [6, 4], 2.0);
  const stIdx = clamp(inspectStep, 0, res.tSteps);
  if (showMethod === "both" || showMethod === "ppo") {
    plot(res.ppoTraj[Math.min(stIdx, res.ppoTraj.length - 1)], PALETTE.orange, undefined, 2.2);
  }
  if (showMethod === "both" || showMethod === "dp") {
    plot(res.dpTraj[Math.min(stIdx, res.dpTraj.length - 1)], PALETTE.green, undefined, 2.5);
  }
  if (showMethod === "op") {
    plot(res.opTraj[Math.min(stIdx, res.opTraj.length - 1)], PALETTE.purple, undefined, 2.5);
  }

  drawPillLabel(ctx, "Target u* (dash) · DP (green) · PPO (orange)", px0 + pw * 0.5, py0 - 9, {
    font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("x = −1", px0 + 18, py0 + ph + 15);
  ctx.fillText("domain x (pinned 0 at walls)", px0 + pw * 0.5, py0 + ph + 15);
  ctx.fillText("x = +1", px0 + pw - 18, py0 + ph + 15);
}

function drawConvergenceOrGradPanel(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  res: BurgersControlEvalResult,
  stage: string
) {
  if (stage === "grad") {
    const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Backward Gradient Norm ||∂J/∂a_t||", "Raw BPTT vs. SBPTT", PALETTE.red);
    const padL = 40;
    const padR = 14;
    const padT = 18;
    const padB = 26;
    const pw = Math.max(40, inner.w - padL - padR);
    const ph = Math.max(40, inner.h - padT - padB);
    const px0 = inner.x + padL;
    const py0 = inner.y + padT;
    const maxG = Math.max(0.5, ...res.dpGradNorms, ...res.sbpttGradNorms) * 1.1;
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(px0, py0, pw, ph);
    const plot = (arr: number[], color: string, dash?: number[]) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.3;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      arr.forEach((v, t) => {
        const px = px0 + (t / Math.max(1, arr.length - 1)) * pw;
        const py = py0 + ph - (clamp(v, 0, maxG) / maxG) * ph;
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    };
    plot(res.dpGradNorms, PALETTE.red);
    plot(res.sbpttGradNorms, PALETTE.green, [5, 3]);
    drawPillLabel(ctx, "Raw BPTT (red) vs. Truncated SBPTT (green)", px0 + pw * 0.5, py0 - 9, {
      font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace"
    });
    ctx.fillStyle = PALETTE.sub;
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.fillText("early t = 0", px0 + 24, py0 + ph + 15);
    ctx.fillText("late t = 15", px0 + pw - 24, py0 + ph + 15);
    return;
  }

  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, "Terminal Error vs. Optimization Step", "DP vs. PPO-clip", PALETTE.green);
  const padL = 38;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const maxE = Math.max(1.2, ...res.dpLossCurve, ...res.ppoLossCurve) * 1.08;
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);
  const plot = (arr: number[], color: string) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    arr.forEach((v, i) => {
      const px = px0 + (i / Math.max(1, arr.length - 1)) * pw;
      const py = py0 + ph - (clamp(v, 0, maxE) / maxE) * ph;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  };
  plot(res.ppoLossCurve, PALETTE.orange);
  plot(res.dpLossCurve, PALETTE.green);
  drawPillLabel(ctx, `DP: ${res.dpTerminalErr.toFixed(2)} · PPO: ${res.ppoTerminalErr.toFixed(2)}`, px0 + pw * 0.5, py0 - 9, {
    font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace"
  });
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("early updates", px0 + 36, py0 + ph + 15);
  ctx.fillText("final updates", px0 + pw - 36, py0 + ph + 15);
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
    "Drag the timeline scrub handle across steps 0..16, raise PPO episode budget, add hierarchical OP sub-goals, or steepen chaosGain.",
  landmarkPapers: ["thuerey2021pbdl", "holl2019pdecontrol", "schulman2017ppo", "schnell2024sbptt"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-wave-steering",
      kicker: "Optimal PDE Control",
      title: "Pushing a Fluid Wave Into a New Shape",
      body: "Imagine guiding a single puff of dye across a tank to match a target silhouette 16 steps later while spending as little jet energy as possible. On the left chart, the faint gray bump is the starting 1D Burgers wave `u₀` (centered left of zero), and the dashed black profile is the target wave `u*` (shifted right with a negative dip). Every cell carries its own actuator force `a_{t,i}` across `N = 32` cells.",
      callout: "32 spatial actuators × 16 steps = 512 continuous control knobs coupled by fluid advection and diffusion.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-ppo-variance",
      kicker: "Model-Free RL",
      title: "Black-Box PPO Explores Blindly Without Derivatives",
      body: "**Proximal Policy Optimization (`PPO-clip`)** treats the fluid simulator as an opaque box: it tries random Gaussian force nudges, observes a scalar terminal reward `−||u_T − u*||²`, and clips probability-ratio updates so policies never jump too far. On the right convergence curve, orange `PPO` drops noisily and slowly because one scalar score has to guess how all 512 actuators contributed.",
      callout: "RL only needs forward rollouts, making it robust to black-box engines, yet sample-hungry in high dimensions.",
      presetPatch: { method: "ppo", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-dp-adjoint",
      kicker: "Exact Adjoint Gradients",
      title: "Differentiable Physics Tells Every Cell How to Push",
      body: "By backpropagating **exact discrete reverse-mode adjoints** through the Burgers solver, **Differentiable Physics (`DP`)** hands every actuator `(t, i)` its precise gradient `∂J/∂a_{t,i}` in a single backward sweep! On the left chart, green `DP` lands tightly on the dashed black target silhouette using less wasted force energy than undirected exploration.",
      callout: "One backward pass gives all 512 exact partial derivatives simultaneously.",
      presetPatch: { method: "both", effortWeight: 0.025, subgoalLevels: 1, chaosGain: 1.0, ppoBudget: 96 },
      canvasStage: "compare",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-chaos-sbptt",
      kicker: "Long-Horizon Tradeoff",
      title: "When Long Adjoints Explode, Sub-Goals & SBPTT Help",
      body: "Exact gradients are not a free lunch forever: when nonlinear convective gain turns steep or chaotic, multiplying Jacobians backward across 16 steps causes **raw BPTT gradient norms** (red curve, right) to explode exponentially! Breaking the task into **hierarchical Objective Planner (`OP`) sub-goals** and truncating backward windows (**`SBPTT`**, green dashed) keeps gradients bounded.",
      callout: "Honest engineering tradeoff: exact DP dominates smooth horizons; truncation and RL stabilize stiff or discontinuous cliffs.",
      presetPatch: { method: "op", effortWeight: 0.025, subgoalLevels: 4, chaosGain: 2.5, ppoBudget: 96 },
      canvasStage: "grad",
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
      body: "Right now orange `PPO` has only `72` rollouts to coordinate 32 actuators, so it lags far behind green `DP` (which receives exact solver gradients every sweep). Raise **PPO Rollout Budget** up to **`>= 288` episodes** and watch how slowly black-box exploration reduces terminal error compared to DP.",
      tryPrompt: "Drag PPO Rollout Budget >= 288 eps and compare the final orange curve against green DP.",
      presetPatch: { method: "both", ppoBudget: 72, effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      visibleControls: ["ppoBudget", "method"],
      goal: {
        prompt: "Raise PPO Rollout Budget >= 288 episodes",
        check: (_sim, p) => Number(p.ppoBudget) >= 288,
        progressText: (_sim, p) => `Budget = ${Math.round(Number(p.ppoBudget))} eps`
      },
      whyExplanation:
        "Even with a compact 6-mode policy parameterization, PPO must infer ascent directions from noisy scalar rewards. Increasing rollouts lowers Monte Carlo variance gradually, whereas DP computes exact analytic gradients from step one.",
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
      body: "In Step 1, we ignored how hard the jets were pushing. Real fluid pumps and robot thrusters pay a steep energy cost `½ λ_f Σ ||a_t||²`. Raise **Force Penalty (`λ_f`)** to `>= 0.02` and observe both the left target profile and the Live Inspector energy readout: stronger force penalties keep actuators gentle while leaving slightly more residual shape mismatch.",
      tryPrompt: "Raise Force Penalty λ_f >= 0.02 to see the accuracy-vs-energy tradeoff.",
      presetPatch: { method: "dp", effortWeight: 0.001, chaosGain: 1.0, subgoalLevels: 1 },
      canvasStage: "compare",
      visibleControls: ["effortWeight", "method"],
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
        note: "Mirrors the terminal target plus step-wise force penalty in pbdl-book ch. reinflearn.",
        citations: ["thuerey2021pbdl"]
      }
    },
    {
      id: "step-3-op-subgoals",
      title: "Break Long Horizons Into OP + CFE Sub-Goals",
      bridgePages: [
        {
          id: "bridge-012-op",
          title: "Predictor-Corrector Control Planning",
          body: "Instead of pushing every gradient all the way from `t = 16` back to `t = 0`, **Holl et al. (2020)** split control into two networks: an **Objective Planner (`OP`)** that sketches faint purple intermediate wave snapshots, and a **Control Force Estimator (`CFE`)** that drives short segments cleanly between them.",
          callout: "Faint purple dashed curves mark intermediate sub-goal targets generated along the horizon."
        }
      ],
      body: "On `1`-segment direct control, a single long trajectory must coordinate every nonlinear interaction at once. Switch to **`OP+CFE`** and raise **OP Sub-Goal Splits** to **`>= 3`** so the controller chains shorter, easier Burgers adjoint segments across the 16-step horizon.",
      tryPrompt: "Select OP+CFE and increase OP Sub-Goal Splits >= 3.",
      presetPatch: { method: "op", subgoalLevels: 1, effortWeight: 0.025, chaosGain: 1.2 },
      canvasStage: "compare",
      visibleControls: ["method", "subgoalLevels"],
      goal: {
        prompt: "Enable OP+CFE with >= 3 sub-goal splits",
        check: (_sim, p) => String(p.method) === "op" && Number(p.subgoalLevels) >= 3,
        progressText: (_sim, p) => `Mode=${String(p.method)}, Splits=${Math.round(Number(p.subgoalLevels))}`
      },
      whyExplanation:
        "Splitting a 16-step nonlinear control problem into 3 or 4 short sub-goal legs cuts Jacobian chain depth proportionally, keeping optimization smooth and predictable.",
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
      body: "In Step 3, sub-goals shortened the forward plan. Now turn **Nonlinearity / Chaos** up to **`>= 2.2`** and inspect the right gradient-norm plot (`||∂J/∂a_t||` backward from `t = 15` to `0`). Unclipped **raw BPTT** (red) grows sharply toward `t = 0` because repeated nonlinear Jacobian multiplications amplify error exponentially! Compare green dashed **Stabilized BPTT (`SBPTT`)**, which resets backward chains every short window to keep gradients usable.",
      tryPrompt: "Raise Nonlinearity / Chaos >= 2.2 to expose raw BPTT blowup vs. bounded SBPTT.",
      presetPatch: { method: "op", subgoalLevels: 4, chaosGain: 1.1, effortWeight: 0.025 },
      canvasStage: "grad",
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
        "Just like chaotic weather sensitivity, multiplying convective Jacobians with singular values above 1 across many time steps blows up gradient magnitude at early steps. Windowed truncation (`SBPTT`) bounds variance at the cost of shorter long-range credit.",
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
        "Policy-gradient RL explores via random action perturbations weighted by scalar advantage, incurring high variance across 32 × 16 actuators. DP differentiates straight through the solver to get exact sensitivities simultaneously."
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
        "Clipping r_t keeps each policy update inside a safe trust region around the rollout-collection policy, preventing one lucky or noisy batch from collapsing performance."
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
        "Separating high-level waypoint planning (OP) from local force generation (CFE) cuts adjoint chain lengths into short, manageable segments across long trajectories."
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
        "Quadratic force regularization spreads actuation smoothly over the horizon and shrinks total energy spent, trading off a modest rise in terminal tracking error."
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
        "Terminal error at t = 16 multiplies backward through 16 Jacobians to reach t = 0, versus 1 Jacobian to reach t = 15. When step amplification exceeds 1, early-time gradients blow up exponentially."
    }
  ],
  diveDeeper: [
    {
      id: "dd-012-pbdl-rl",
      title: "pbdl-book Burgers RL vs. DP Benchmark",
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
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });
    const inner = { x: panels.left.x + 12, y: panels.left.y + 36, w: panels.left.w - 24, h: panels.left.h - 48 };
    const frac = clamp(state.sim.inspectStep / Math.max(1, state.sim.res.tSteps), 0, 1);
    return [{ id: "step-scrub", x: inner.x + 34 + frac * Math.max(40, inner.w - 46), y: inner.y + inner.h - 38, radius: 10, label: `t=${state.sim.inspectStep}` }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab012Sim) {
    if (handleId === "step-scrub") {
      const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });
      const inner = { x: panels.left.x + 46, w: Math.max(40, panels.left.w - 70) };
      const frac = clamp((ctx.x - inner.x) / inner.w, 0, 1);
      sim.inspectStep = Math.round(frac * sim.res.tSteps);
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab012Sim>) {
    ensureSim012(state.sim, state.params);
    const stage = String(state.canvasStage ?? (state.mode === "sandbox" ? "compare" : "compare"));
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 14, gap: 12, leftFrac: 0.54 });
    drawWaveformPanel(ctx, toSafeRect(panels.left, safe), state.sim.res, String(state.params.method ?? "both"), state.sim.inspectStep);
    drawConvergenceOrGradPanel(ctx, toSafeRect(panels.right, safe), state.sim.res, stage);
    for (const h of this.getHandles?.(safe, state) ?? []) {
      drawDragHandle(ctx, h, {
        active: state.activeHandle === h.id,
        hovered: state.hoveredHandle === h.id,
        accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue
      });
    }
    if (panels.left.h >= 210) {
      drawBadge(ctx, "Drag dot inside frame to scrub t = 0..16", panels.left.x + panels.left.w * 0.5, panels.left.y + panels.left.h - 46, PALETTE.blue);
    }
  },
  Inspector: Lab012Inspector
};
