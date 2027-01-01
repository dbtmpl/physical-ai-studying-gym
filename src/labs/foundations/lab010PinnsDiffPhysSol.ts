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
  isHandleFocused,
  viridis
} from "../../components/canvasPrimitives";
import {
  type BurgersPinnResult,
  type SolBurgersResult,
  evaluateSolBurgers,
  solveBurgersPinn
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

export interface Lab010Sim {
  probeTimeIdx: number;
  shiftXc: number;
  lastParamShiftXc?: number;
  pinnRes: BurgersPinnResult;
  solRes: SolBurgersResult;
  lastKey: string;
}

function ensureSim010(sim: Lab010Sim, params: LabParams): void {
  const paramShift = params.shiftXc !== undefined ? clamp(Number(params.shiftXc), -0.4, 0.4) : undefined;
  if (paramShift !== undefined && paramShift !== sim.lastParamShiftXc) {
    sim.shiftXc = paramShift;
    sim.lastParamShiftXc = paramShift;
  }
  const shift = clamp(sim.shiftXc, -0.4, 0.4);
  sim.shiftXc = shift;
  const alphaBc = clamp(Number(params.alphaBc ?? 1.0), 0.1, 4.0);
  const alphaPde = clamp(Number(params.alphaPde ?? 1.0), 0.05, 4.0);
  const iters = Math.round(clamp(Number(params.pinnIters ?? 100), 0, 180));
  const variant = String(params.pinnVariant ?? "autodiff") === "stencil" ? "stencil" : "autodiff";
  const solModeRaw = String(params.solMode ?? "sol");
  const solMode: "non" | "pre" | "sol" =
    solModeRaw === "non" ? "non" : solModeRaw === "pre" ? "pre" : "sol";
  const unrollK = Math.round(clamp(Number(params.unrollK ?? 8), 1, 16));

  const key = `${shift.toFixed(2)}|${alphaBc.toFixed(2)}|${alphaPde.toFixed(2)}|${iters}|${variant}|${solMode}|${unrollK}`;
  if (key !== sim.lastKey) {
    sim.pinnRes = solveBurgersPinn({ alphaBc, alphaPde, iters, shiftXc: shift, variant });
    sim.solRes = evaluateSolBurgers({ mode: solMode, unrollK, shiftXc: shift });
    sim.lastKey = key;
  }
}

const Lab010Inspector: React.FC<LabInspectorProps<Lab010Sim>> = ({ sim, params }) => {
  ensureSim010(sim, params);
  const p = sim.pinnRes;
  const s = sim.solRes;
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "PINN Soft-Constraint Diagnostics"),
      React.createElement("div", null, `BC / IC Error: ${p.bcError.toFixed(4)}`),
      React.createElement("div", null, `PDE Residual |R|: ${p.pdeResidual.toFixed(4)}`),
      React.createElement("div", null, `Gradient Cosine(BC, PDE): ${p.gradCosine.toFixed(3)}`),
      React.createElement("div", null, `Trajectory MAE: ${p.trajMae.toFixed(4)}`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Solver-in-the-Loop (SOL) Rollout"),
      React.createElement("div", null, `Coarse Final MAE: ${s.coarseFinalMae.toFixed(4)}`),
      React.createElement("div", null, `Active Model MAE: ${s.finalMae.toFixed(4)}`),
      React.createElement("div", null, `Error Reduction vs Coarse: ${s.maeReductionRatio.toFixed(2)}x`),
      React.createElement(
        "div",
        { style: { color: PALETTE.sub, marginTop: "4px", fontSize: "11px" } },
        `Weights θ = [${s.correctorWeights.map((v) => v.toFixed(3)).join(", ")}]`
      )
    )
  );
};

function drawHeatmap(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  grid: number[][],
  title: string,
  subtitle: string,
  accent: string,
  probeTimeIdx: number
) {
  let maxR = 0;
  for (const row of grid) {
    for (const v of row) {
      if (v > maxR) maxR = v;
    }
  }
  const peak = 1.5;
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, title, `${subtitle} · max |R| = ${maxR.toFixed(3)} · 0..1.5`, accent);
  const narrow = inner.w < 340;
  const padL = narrow ? 30 : 38;
  const padB = 24;
  const padT = narrow ? 14 : 8;
  const padR = 10;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padB - padT);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const nt = grid.length;
  const nx = grid[0].length;
  const cw = pw / nx;
  const ch = ph / nt;

  for (let t = 0; t < nt; t++) {
    for (let i = 0; i < nx; i++) {
      const val = Math.sqrt(clamp(grid[t][i] / peak, 0, 1));
      ctx.fillStyle = viridis(val, 0.92);
      ctx.fillRect(px0 + i * cw, py0 + (nt - 1 - t) * ch, cw + 0.6, ch + 0.6);
    }
  }

  ctx.strokeStyle = PALETTE.slate;
  ctx.lineWidth = 1;
  ctx.strokeRect(px0, py0, pw, ph);

  const sliceY = py0 + (nt - 1 - clamp(probeTimeIdx, 0, nt - 1)) * ch + ch * 0.5;
  ctx.save();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(px0, sliceY);
  ctx.lineTo(px0 + pw, sliceY);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("x = −1", px0 + 18, py0 + ph + 15);
  ctx.fillText("space x (m)", px0 + pw * 0.5, py0 + ph + 15);
  ctx.fillText("x = +1", px0 + pw - 18, py0 + ph + 15);

  ctx.save();
  ctx.translate(inner.x + 12, py0 + ph * 0.5);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText("time t →", 0, 0);
  ctx.restore();
}

function drawProfilePlot(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  xGrid: number[],
  curves: { values: number[]; color: string; label: string; dash?: number[]; width?: number }[],
  title: string,
  subtitle: string,
  accent: string
) {
  const inner = drawPanelFrame(ctx, box.x, box.y, box.w, box.h, title, subtitle, accent);
  const narrow = inner.w < 340;
  const padL = narrow ? 30 : 36;
  const padR = 10;
  const padT = 22;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;

  const yMin = -0.9;
  const yMax = 1.25;
  const toX = (x: number) => px0 + ((x + 1) * 0.5) * pw;
  const toY = (u: number) => py0 + ((yMax - clamp(u, yMin - 0.1, yMax + 0.1)) / (yMax - yMin)) * ph;

  // Zero axis
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px0, toY(0));
  ctx.lineTo(px0 + pw, toY(0));
  ctx.stroke();

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  for (const c of curves) {
    ctx.save();
    ctx.strokeStyle = c.color;
    ctx.lineWidth = c.width ?? 2.2;
    if (c.dash) ctx.setLineDash(c.dash);
    ctx.beginPath();
    c.values.forEach((v, i) => {
      const px = toX(xGrid[i]);
      const py = toY(v);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Inline legend row (responsive pill row so labels never clip on mobile)
  drawPillRow(
    ctx,
    curves.map((c) => ({ text: c.label, color: c.color, border: `${c.color}55` })),
    px0,
    py0 - 19,
    pw,
    {
      align: "left",
      font: narrow
        ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
      gapX: 4,
      rowH: 17,
      padX: 5,
      padY: 1.5
    }
  );

  ctx.fillStyle = PALETTE.sub;
  ctx.textAlign = "center";
  ctx.fillText("x = −1", px0 + 18, py0 + ph + 15);
  ctx.fillText("position x", px0 + pw * 0.5, py0 + ph + 15);
  ctx.fillText("x = +1", px0 + pw - 18, py0 + ph + 15);
  ctx.textAlign = "right";
  ctx.fillText("1.0", px0 - 5, toY(1.0));
  ctx.fillText("0", px0 - 5, toY(0));
  ctx.fillText("-0.6", px0 - 5, toY(-0.6));
}

function drawErrorGrowthPlot(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  coarseErr: number[],
  predErr: number[],
  probeT: number,
  solMode: string,
  reductionRatio: number
) {
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    "Autoregressive Error vs. Time Step",
    `${solMode.toUpperCase()} · ${reductionRatio.toFixed(2)}× vs coarse`,
    PALETTE.blue
  );
  const narrow = inner.w < 340;
  const padL = narrow ? 32 : 38;
  const padR = 10;
  const padT = 22;
  const padB = 24;
  const pw = Math.max(40, inner.w - padL - padR);
  const ph = Math.max(40, inner.h - padT - padB);
  const px0 = inner.x + padL;
  const py0 = inner.y + padT;
  const maxE = 0.45;
  const n = coarseErr.length - 1;
  const toX = (t: number) => px0 + (t / Math.max(1, n)) * pw;
  const toY = (e: number) => py0 + ph - (e / maxE) * ph;

  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(px0, py0, pw, ph);

  const plotLine = (arr: number[], color: string, dash?: number[]) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    arr.forEach((v, i) => {
      if (i === 0) ctx.moveTo(toX(i), toY(v));
      else ctx.lineTo(toX(i), toY(v));
    });
    ctx.stroke();
    ctx.restore();
  };

  ctx.save();
  ctx.beginPath();
  ctx.rect(px0, py0, pw, ph);
  ctx.clip();
  plotLine(coarseErr, PALETTE.orange, [5, 4]);
  plotLine(predErr, solMode === "sol" ? PALETTE.green : PALETTE.red);

  const vx = toX(clamp(probeT, 0, n));
  ctx.strokeStyle = PALETTE.blue;
  ctx.lineWidth = 1.3;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(vx, py0);
  ctx.lineTo(vx, py0 + ph);
  ctx.stroke();
  ctx.restore();

  drawPillLabel(
    ctx,
    narrow ? `Coarse vs ${solMode.toUpperCase()} (${reductionRatio.toFixed(2)}×)` : `Coarse (orange) vs. ${solMode.toUpperCase()} (${reductionRatio.toFixed(2)}× ↓)`,
    px0 + pw * 0.5,
    py0 - 10,
    {
      color: PALETTE.ink,
      font: narrow
        ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
      bounds: inner
    }
  );
  ctx.fillStyle = PALETTE.sub;
  ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.fillText("t = 0", px0 + 12, py0 + ph + 14);
  ctx.fillText("rollout step t", px0 + pw * 0.5, py0 + ph + 14);
  ctx.fillText(`t = ${n}`, px0 + pw - 14, py0 + ph + 14);
  ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = PALETTE.mute;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const errTicks = ph >= 42 ? [0, 0.2, 0.4] : [0, 0.4];
  for (const et of errTicks) {
    ctx.fillText(et === 0 ? "0" : et.toFixed(1), px0 - 5, clamp(toY(et), py0 + 5, py0 + ph - 3));
  }
}

export const lab010PinnsDiffPhysSol: LabDefinition<Lab010Sim> = {
  slug: "pinns-vs-diffphys-solver-in-loop",
  code: "0.10",
  pillarId: "foundations",
  title: "PINNs vs. Differentiable Physics & SOL",
  shortTitle: "PINNs vs. DP & SOL",
  subtitle:
    "Contrast soft PDE-residual collocation (PINNs) against discrete Differentiable Physics adjoints and unrolled Solver-in-the-Loop (SOL) correction on 1D Burgers waves.",
  tags: ["Physics Theory", "ML Architecture", "Foundational"],
  previewKind: "sol",
  controlsSummary:
    "Drag the time-slice handle on the Burgers residual map or switch between NON, PRE, and K-step unrolled SOL.",
  landmarkPapers: ["thuerey2021pbdl", "raissi2019pinn", "um2020sol", "tompson2017", "holl2024phiflow"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: PINNs vs. DP & SOL",
      body: "Imagine pushing a sharp crest of water down a narrow `2`-meter trough pinned still at both walls ($x = -1$ and $x = +1$). In this lab, you will explore why fast coarse grids smear sharp waves, and compare two neural remedies: soft physics penalties (PINNs) versus keeping a differentiable solver inside the loop (SOL). You will test why long rollouts expose subtle drift and how unrolled solver feedback keeps predictions accurate.",
      callout: "Contrast soft PDE-residual collocation (PINNs) against discrete Differentiable Physics adjoints and unrolled Solver-in-the-Loop (SOL) correction on 1D Burgers waves.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-wave-blur",
      kicker: "PDE Integration Choices",
      title: "Why Coarse Waves Smear Out Before Shock Time",
      body: "The wave obeys the **1D viscous Burgers equation**, $\\partial_t u + u\\,\\partial_x u = \\nu\\,\\partial_{xx} u$. Taller crests travel faster and steepen into a front ($u\\,\\partial_x u$), while fluid friction (**viscosity** $\\nu$) smooths sharp cliffs ($\\nu\\,\\partial_{xx} u$).\n\nOn screen right now, the dashed black curve is an accurate **fine reference** ($N = 96$ cells), while the solid orange curve is a fast **coarse solver** ($N = 24$ wide cells). Even with the exact same viscosity $\\nu$, the orange peak flattens much faster. That extra damping is a **numerical discretization artifact** called **truncation error** (artificial grid diffusion $\\nu_{\\mathrm{num}} \\propto |u|\\Delta x / 2$), not extra fluid friction. Fine grids are accurate yet slow; coarse grids are fast yet blurry. Next, we compare two neural ways to close that gap.",
      callout: "Only Fine ($N = 96$) and Coarse ($N = 24$) appear here: orange peak loss is numerical grid smearing, not physical viscosity.",
      presetPatch: { solMode: "sol", unrollK: 1, shiftXc: 0, alphaBc: 1.0, alphaPde: 1.0, pinnIters: 100, pinnVariant: "autodiff" },
      canvasStage: "coarse-only",
      hudIndices: [2],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-pinn-collocation",
      kicker: "Soft Constraints",
      title: "Approach 1: Soft Physics Penalties (PINNs)",
      body: "Slide 1 showed why a coarse grid smears a sharp Burgers wave. Our first neural strategy skips the grid stepper altogether and fits a smooth coordinate network $u_\\theta(x, t)$ directly, called a **Physics-Informed Neural Network** (**PINN**).\n\nTraining balances two **soft penalties**: $\\mathcal{L}_{\\mathrm{PINN}} = \\alpha_{\\mathrm{BC}}\\|u_\\theta - u_0\\|_\\Gamma^2 + \\alpha_{\\mathrm{PDE}}\\|R(x, t)\\|_\\Omega^2$. Here $\\alpha_{\\mathrm{BC}}$ anchors the walls (`BC`) and starting wave (`IC`), while $\\alpha_{\\mathrm{PDE}}$ penalizes the interior **PDE residual** $R = \\partial_t u_\\theta + u_\\theta\\,\\partial_x u_\\theta - \\nu\\,\\partial_{xx} u_\\theta$ at scattered **collocation points**.\n\nOn the left space-time heatmap, $|R(x, t)|$ runs from dark purple (zero violation) to yellow (broken Burgers law), and the white dashed line selects the green slice on the right. Watch gradient alignment $\\cos(g_{\\mathrm{BC}}, g_{\\mathrm{PDE}})$: `+1` means both losses pull weights together, while negative values reveal a **gradient tug-of-war** between interior physics and boundary anchoring. Next, we test what happens when the starting wave shifts.",
      callout: "A PINN balances two competing soft losses at once: boundary/initial anchors ($\\alpha_{\\mathrm{BC}}$) and interior PDE residuals ($\\alpha_{\\mathrm{PDE}}$).",
      presetPatch: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 40, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-pinn-shift",
      kicker: "Generalization Limit",
      title: "The Catch: Single-Instance PINNs Break When Waves Shift",
      body: "Slide 2 showed how soft PDE penalties fit a single Burgers wave centered at $x_c = 0$. In real engineering, however, we rarely simulate one frozen scenario. We need to evaluate shifted waves, new gusts, or perturbed starts without retraining from scratch. Because a single-instance PINN learns one static coordinate map $u_{\\theta^*}(x, t)$ for one starting profile $u_0$, it never learns a general time-stepping operator $\\mathcal{P}^t(u_0)$.\n\nLook at the live plot after shifting the true starting wave sideways to $x_c = +0.35\\,\\mathrm{m}$. That shifted profile is **Out-of-Distribution** (**OOD**) for the memorized weights $\\theta^*$.\n\nOn the right slice chart, the green un-retrained PINN stays stuck near $x = 0$ and splits sharply from the dashed black reference wave. That failure is a **model-formulation (amortization) artifact** of single-instance optimization, not a flaw in the Burgers PDE. Every new starting shape forces fresh retraining. Next, we see how keeping a differentiable solver inside the loop cures this gap.",
      callout: "Notice the red OOD warning: soft coordinate collocation memorizes one space-time trajectory rather than a family of shifted flows.",
      presetPatch: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 120, shiftXc: 0.35, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-sol-loop",
      kicker: "Differentiable Physics",
      title: "Approach 2: Keeping the Coarse Solver Inside the Loop (SOL)",
      body: "Slide 3 exposed why memorizing one space-time field breaks when the starting wave shifts. **Differentiable Physics** (**DP**) takes the opposite approach: keep the fast coarse Burgers stepper $\\mathcal{P}_s$ right inside the forward pass and propagate exact **reverse-mode Vector-Jacobian Product** (**VJP**) gradients backward through time.\n\nInstead of predicting the whole wave from scratch, **Solver-in-the-Loop** (**SOL**) adds a tiny `3`-parameter local stencil corrector $\\mathcal{C}_\\theta$ inside each coarse step, $s_{t+1} = \\mathcal{P}_s(s_t + \\mathcal{C}_\\theta(s_t))$, and unrolls $K$ coupled steps during training.\n\nInspect both panels on the shifted wave ($x_c = +0.35\\,\\mathrm{m}$). On the left, green `SOL` tracks the sharp dashed black fine reference while uncorrected orange `Coarse` smears downward. On the right, **Autoregressive Error vs. Time Step** plots **Mean Absolute Error** (**MAE**) across `24` steps, keeping green `SOL` well below orange `Coarse`. Because $\\mathcal{P}_s$ moves any new wave physically while $\\mathcal{C}_\\theta$ cancels only local grid blur, `SOL` generalizes across shifts. Next, you will test PINN collapse, OOD failure, and unrolled `SOL` yourself.",
      callout: "Keeping $\\mathcal{P}_s$ inside the loop lets local $\\mathcal{C}_\\theta$ cancel coarse truncation error cleanly across shifted initial waves.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.35 },
      canvasStage: "sol",
      hudIndices: [2, 3],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    alphaBc: 1.0,
    alphaPde: 1.0,
    pinnIters: 80,
    pinnVariant: "autodiff",
    solMode: "pre",
    unrollK: 2,
    shiftXc: 0.0
  },
  controls: [
    {
      kind: "slider",
      key: "alphaBc",
      label: "BC / IC Weight (α_BC)",
      min: 0.1,
      max: 4.0,
      step: 0.1,
      format: (v) => v.toFixed(1)
    },
    {
      kind: "slider",
      key: "alphaPde",
      label: "PDE Weight (α_PDE)",
      min: 0.05,
      max: 4.0,
      step: 0.05,
      format: (v) => v.toFixed(2)
    },
    {
      kind: "slider",
      key: "pinnIters",
      label: "PINN Training Steps",
      min: 0,
      max: 180,
      step: 10,
      format: (v) => `${Math.round(v)}`
    },
    {
      kind: "segment",
      key: "pinnVariant",
      label: "Residual Derivatives",
      options: [
        { value: "autodiff", label: "Autodiff" },
        { value: "stencil", label: "FD Stencil" }
      ]
    },
    {
      kind: "segment",
      key: "solMode",
      label: "Corrector Mode",
      options: [
        { value: "non", label: "NON (No Solver)" },
        { value: "pre", label: "PRE (K=1 Offline)" },
        { value: "sol", label: "SOL (Unrolled)" }
      ]
    },
    {
      kind: "slider",
      key: "unrollK",
      label: "Unroll Horizon (K steps)",
      min: 1,
      max: 16,
      step: 1,
      format: (v) => `${Math.round(v)}`,
      visibleWhen: (p) => p.solMode === "sol"
    },
    {
      kind: "slider",
      key: "shiftXc",
      label: "Shift Wave IC (x_c)",
      min: -0.4,
      max: 0.4,
      step: 0.05,
      unit: "m",
      format: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}`
    }
  ],
  presets: [
    {
      id: "pinn-stiff-conflict",
      label: "Stiff Multi-Loss PINN",
      description: "Over-weighting PDE residual relative to BC/IC flattens the wave toward trivial u = 0.",
      params: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 100, pinnVariant: "autodiff", shiftXc: 0 }
    },
    {
      id: "pinn-shifted-fail",
      label: "Shifted-IC PINN Failure",
      description: "Moving the starting wave x_c = +0.35 breaks a single-instance PINN without retraining.",
      params: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 120, pinnVariant: "autodiff", shiftXc: 0.35 }
    },
    {
      id: "pre-rollout-drift",
      label: "PRE (K=1 Offline Drift)",
      description: "Offline 1-step corrector lacks solver feedback and accumulates error over 24 steps.",
      params: { solMode: "pre", unrollK: 1, shiftXc: 0 }
    },
    {
      id: "sol-unrolled-k8",
      label: "SOL (K=8 Unrolled DP)",
      description: "Unrolling through the differentiable Burgers solver corrects coarse diffusion cleanly.",
      params: { solMode: "sol", unrollK: 8, shiftXc: 0.3 }
    }
  ],
  steps: [
    {
      id: "step-1-pinn-balance",
      title: "Balance Competing PINN Loss Weights",
      body: "On screen right now, the green PINN curve sits nearly flat near $u \\approx 0$, far below the dashed black Burgers wave, yet the left space-time heatmap looks dark purple (tiny interior PDE residual $|R|$!) while gradient cosine alignment $\\cos(g_{\\mathrm{BC}}, g_{\\mathrm{PDE}})$ is negative.\n\nA colleague inspects that dark purple heatmap and claims the PINN simply needs stronger physics enforcement, or more training iterations alone, to sharpen the missing wave crest. Test that claim directly on the live solver (you can also drag **Time t** on the heatmap and compare **Autodiff** against **FD Stencil**) to uncover why the wave collapsed and recover both accurate boundaries (`BC < 0.08`) and full trajectory tracking (`MAE < 0.12`).",
      tryPrompt: "Falsify the colleague's claim and escape the flat-wave collapse so BC/IC error drops below `0.08` and full trajectory MAE drops below `0.12`.",
      presetPatch: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 110, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      focusHandles: ["time-slice"],
      hudIndices: [0, 1],
      visibleControls: ["alphaBc", "alphaPde", "pinnIters", "pinnVariant"],
      showInspectorInGuided: true,
      goal: {
        prompt: "Escape trivial flat collapse so BC/IC error drops below `0.08` and full trajectory MAE drops below `0.12`.",
        hint: "What PDE residual does the flat function $u(x, t) \\equiv 0$ produce in $\\partial_t u + u\\,\\partial_x u - \\nu\\,\\partial_{xx} u$, and how does the ratio $\\alpha_{\\mathrm{BC}} / \\alpha_{\\mathrm{PDE}}$ tilt the tug-of-war between zero residual and anchoring the wave?",
        check: (sim, p) => {
          ensureSim010(sim, p);
          return sim.pinnRes.bcError < 0.08 && sim.pinnRes.trajMae < 0.12;
        },
        progressText: (sim, p) => {
          ensureSim010(sim, p);
          return `BC=${sim.pinnRes.bcError.toFixed(3)}, MAE=${sim.pinnRes.trajMae.toFixed(3)}, cos=${sim.pinnRes.gradCosine.toFixed(2)}`;
        }
      },
      microCheck: {
        question:
          "During PINN training, you observe $\\cos(g_{\\text{BC}}, g_{\\text{PDE}}) < 0$, tiny interior PDE residual $|R| \\approx 0$, and a predicted Burgers wave collapsing toward $u \\approx 0$. What is causing this failure?",
        options: [
          "The coarse grid spacing $\\Delta x$ is too wide, adding Lax-Friedrichs artificial viscosity.",
          "The interior PDE term overwhelms boundary anchors and pulls weights toward the trivial null-space solution $u \\equiv 0$, which satisfies Burgers with zero residual.",
          "Automatic differentiation vanishes on second derivatives $\\partial_{xx} u$ whenever the wave steepens.",
          "Wall Dirichlet pins at $x = \\pm 1$ reflect negative velocity waves that cancel the crest."
        ],
        correctIndex: 1,
        hint: "If you substitute the constant function $u(x, t) \\equiv 0$ into $\\partial_t u + u\\,\\partial_x u - \\nu\\,\\partial_{xx} u$, what residual value does the PDE loss report?",
        explanation:
          "Constant $u \\equiv 0$ satisfies every term of the homogeneous Burgers PDE identically. When $\\alpha_{\\text{PDE}}$ overwhelms $\\alpha_{\\text{BC}}$, gradient descent minimizes total loss fastest by flattening the wave toward zero, fighting directly against the boundary and initial anchors."
      },
      whyExplanation:
        "You just refuted the stronger-PDE-weight claim and cured multi-objective gradient conflict inside a PINN. Because every homogeneous PDE admits the trivial flat solution $u \\equiv 0$ with zero residual, an oversized $\\alpha_{\\mathrm{PDE}}$ pulls weights straight into flat collapse and produces negative cosine alignment against $g_{\\mathrm{BC}}$. Giving boundary and initial anchors enough weight lets both losses descend cooperatively. The honest tradeoff: hand-tuning fixed soft weights is brittle across stiff PDEs, motivating adaptive NTK/gradient-norm balancing or hard-constrained solvers.",
      takeaway: "Soft PINN penalties must balance boundary and initial anchors against interior PDE residuals to avoid collapsing into trivial $u \\equiv 0$ solutions.",
      formalization: {
        label: "PINN Multi-Objective Soft Loss",
        formula: "\\mathcal{L}_{\\text{PINN}}(\\theta) = \\alpha_{\\text{BC}} \\|u_\\theta - u_0\\|_{\\Gamma}^2 + \\alpha_{\\text{PDE}} \\|\\partial_t u_\\theta + u_\\theta \\partial_x u_\\theta - \\nu \\partial_{xx} u_\\theta\\|_{\\Omega}^2",
        note: "Compares mesh-free automatic differentiation of a coordinate MLP against fixed-grid finite-difference stencils.",
        citations: ["raissi2019pinn", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-pinn-generalization",
      title: "Test Single-Instance Generalization Under IC Shift",
      body: "In Step 1, balanced soft loss weights let the green PINN match the Burgers wave centered at $x_c = 0.00\\,\\mathrm{m}$ with tiny residual across the entire $(x, t)$ domain.\n\nA colleague inspects that clean fit and argues that because the Burgers PDE itself is translation-invariant in $x$, a PINN that satisfies the PDE everywhere will automatically follow the wave if the starting pulse is placed farther right ($x_c > 0$). Put their translation-invariance claim to the test without retraining, and check whether the un-retrained green PINN tracks the moved wave or breaks past `0.14` trajectory MAE.",
      tryPrompt: "Test the colleague's translation-invariance claim on a positively shifted starting wave ($x_c > 0$) to see whether trajectory MAE stays small or climbs above `0.14`.",
      presetPatch: { alphaBc: 1.4, alphaPde: 0.9, pinnIters: 120, shiftXc: 0.0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      focusHandles: ["time-slice"],
      hudIndices: [0, 1],
      visibleControls: ["shiftXc", "pinnVariant"],
      goal: {
        prompt: "Test a positively shifted initial wave ($x_c > 0$) and determine whether the un-retrained PINN's trajectory MAE climbs past `0.14`.",
        hint: "Does the trained coordinate network $u_\\theta(x, t)$ take the new initial wave $u_0$ as an input, or only raw coordinates $(x, t)$?",
        check: (sim, p) => {
          ensureSim010(sim, p);
          return sim.shiftXc >= 0.25 && sim.pinnRes.trajMae > 0.14;
        },
        progressText: (sim, p) => {
          ensureSim010(sim, p);
          return `x_c=${sim.shiftXc.toFixed(2)} m, MAE=${sim.pinnRes.trajMae.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just refuted the translation-invariance claim and exposed the **amortization gap** of single-instance PINNs. Even though the Burgers PDE is translation-invariant, the trained MLP $u_{\\theta^*}(x, t)$ takes only absolute coordinates $(x, t)$ (never the new initial profile $u_0$), so its weights memorized one static surface anchored at $x_c = 0$. The honest tradeoff: amortizing across shifts requires parametric conditioning, neural operators, or a discrete time-stepping solver inside the loop.",
      takeaway: "Classic single-instance PINNs memorize one coordinate surface per training run rather than generalizing across shifted initial conditions.",
      formalization: {
        label: "Amortization Gap",
        formula: "u_{\\text{PINN}}(x, t; \\theta_{x_c=0}) \\not\\approx \\mathcal{P}^t(u_0(\\cdot - x_c))",
        note: "Without conditioning inputs or a time-stepping solver, every new boundary or initial condition demands fresh retraining.",
        citations: ["thuerey2021pbdl"]
      }
    },
    {
      id: "step-3-non-pre-drift",
      title: "Compare Pure NN (NON) vs. Offline 1-Step Corrector (PRE)",
      bridgePages: [
        {
          id: "bridge-010-sol",
          kicker: "Concept Bridge",
          title: "From Space-Time Collocation to Unrolled Solvers",
          body: "Steps 1 and 2 worked on a single space-time field $u_\\theta(x, t)$ that broke when the wave shifted. Now we switch views to a **time-stepping solver loop** evaluated on Step 2's shifted wave ($x_c = +0.25\\,\\mathrm{m}$). The left panel compares dashed black fine reference ($N = 96$), smeared orange coarse solver ($N = 24$), and the active neural model. The right panel tracks **Mean Absolute Error** (**MAE**, average $|u_{\\mathrm{pred}} - u_{\\mathrm{ref}}|$) across `24` **autoregressive** steps where each prediction feeds into step $t + 1$.\n\nThree architectures appear in **Corrector Mode**. **NON** drops the solver and steps the wave with a pure neural network. **PRE** embeds a neural corrector inside the coarse stepper, $s_{t+1} = \\mathcal{P}_s(s_t + \\mathcal{C}_\\theta(s_t))$, trained offline on clean single-step (`K = 1`) fine-grid pairs. **SOL** trains that same corrector inside $K$ unrolled differentiable solver steps. Next, test what bringing $\\mathcal{P}_s$ back via offline `K = 1` training fixes, and what still fails.",
          callout: "Watch the right error curve climb step by step whenever small step-$t$ mistakes feed back into step $t+1$.",
          presetPatch: { solMode: "non", unrollK: 1, shiftXc: 0.25 },
          canvasStage: "sol",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the shifted wave right now, red **NON** (a pure black-box neural stepper with no physical solver) falls badly behind the moving crest and climbs steeply in MAE over `24` steps because it lacks built-in Burgers advection.\n\nAn engineer proposes embedding the coarse solver $\\mathcal{P}_s$ inside the forward pass and training the neural corrector **offline on clean single-step (`K = 1`) pairs** from the fine simulation, arguing that matching one fine step accurately guarantees a drift-free `24`-step rollout without ever differentiating through $\\mathcal{P}_s$. Test that offline single-step hybrid hypothesis against both `NON` and uncorrected orange `Coarse`.",
      tryPrompt: "Test the engineer's offline `K = 1` hybrid hypothesis on the shifted wave and compare its `24`-step rollout curve against `NON` and `Coarse`.",
      presetPatch: { solMode: "non", unrollK: 1, shiftXc: 0.25 },
      canvasStage: "sol",
      focusHandles: ["wave-shift"],
      hudIndices: [2, 3],
      visibleControls: ["solMode", "shiftXc"],
      goal: {
        prompt: "Evaluate the offline single-step (`K = 1`) hybrid corrector to test whether embedding $\\mathcal{P}_s$ alone prevents `24`-step drift.",
        hint: "Which corrector mode retains the coarse Burgers solver $\\mathcal{P}_s$ while training $\\mathcal{C}_\\theta$ strictly on single-step (`K = 1`) offline pairs, and does its error stay flat across `24` steps?",
        check: (_sim, p) => String(p.solMode) === "pre",
        progressText: (_sim, p) => `Mode: ${String(p.solMode).toUpperCase()}`
      },
      whyExplanation:
        "You just uncovered both the win and the blind spot of offline hybrid correction. Putting $\\mathcal{P}_s$ back into the forward pass restored physical advection across the shifted wave, beating solver-free `NON` cleanly. Yet `PRE` refuted the engineer's drift-free claim because of **autoregressive exposure bias**: trained only on pristine fine-grid states $s_t^*$, its tiny step-1 mistakes shift step-2 inputs off-manifold and compound over `24` steps. The honest tradeoff: `PRE` needs no solver VJP, making it a cheap warm-start when a differentiable solver is unavailable.",
      takeaway: "Offline 1-step hybrid correctors preserve physical transport better than pure black-box networks, yet still accumulate autoregressive drift without unrolled solver feedback.",
      formalization: {
        label: "Solver-in-the-Loop Recurrence",
        formula: "\\mathbf{s}_{t+1} = \\mathcal{P}_s\\!\\left(\\mathbf{s}_t + \\mathcal{C}_\\theta(\\mathbf{s}_t)\\right)",
        note: "The neural corrector acts directly inside the coarse time step so the physical solver propagates momentum and boundary invariants.",
        citations: ["um2020sol", "holl2024phiflow"]
      }
    },
    {
      id: "step-4-sol-unroll",
      title: "Cure Drift With K-Step Unrolled SOL Training",
      bridgePages: [
        {
          id: "bridge-010-unroll",
          kicker: "Concept Bridge 4A",
          title: "Reverse-Mode VJP Unrolling & Implicit Solver Adjoints",
          body: "In Step 3, offline `PRE` drifted because it trained only on clean `K = 1` pairs and never felt how tiny step-1 mistakes grew by step `15`. **Solver-in-the-Loop** (**SOL**) closes that loop by unrolling $K$ consecutive coarse solver steps during training and passing exact **reverse-mode VJP** gradients backward through $\\mathcal{P}_s$ into $\\mathcal{C}_\\theta$. Now the corrector feels the downstream cost of its own errors and learns to damp compounding drift.\n\nWait: what if a 2D or 3D fluid solver runs `50` internal **Conjugate Gradient** (**CG**) iterations per step for the Poisson pressure solve $A p = b$ (Lab `0.1`)? Backpropagating through all `50` iterates wastes GPU memory and accumulates rounding noise.\n\nBecause the discrete Laplacian is symmetric self-adjoint ($A^T = A$), differentiable physics uses the **Implicit Function Theorem** to solve one direct linear adjoint system $A \\lambda = \\partial \\mathcal{L} / \\partial p$, keeping multi-step unrolling fast and exact.",
          callout: "Multi-step unrolling teaches $\\mathcal{C}_\\theta$ to cancel coarse truncation error, while implicit adjoints keep backward passes lean.",
          presetPatch: { solMode: "pre", unrollK: 1, shiftXc: 0.25 },
          canvasStage: "sol",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now, offline `PRE` still drifts over `24` steps on the shifted wave ($x_c = +0.25\\,\\mathrm{m}$).\n\nA skeptical reviewer makes two claims: first, that differentiating through just `1` or `2` solver steps is already equivalent to full differentiable physics and longer unroll horizons add memory cost without beating uncorrected `Coarse`; and second, that any corrector trained at $x_c = 0$ will still lose accuracy if you drag **Shift Wave** across the tank. Test both claims directly until the active corrector eliminates compounding drift and undercuts uncorrected `Coarse` final MAE.",
      tryPrompt: "Test the reviewer's short-unroll and shift-fragility claims by finding an unrolled SOL regime that beats uncorrected `Coarse` final MAE, then shifting the wave across the domain.",
      presetPatch: { solMode: "pre", unrollK: 1, shiftXc: 0.25 },
      canvasStage: "sol",
      focusHandles: ["wave-shift"],
      hudIndices: [2, 3],
      visibleControls: ["solMode", "unrollK", "shiftXc"],
      goal: {
        prompt: "Find a multi-step unrolled SOL training regime that eliminates drift and cuts final `24`-step MAE below uncorrected `Coarse`.",
        hint: "Why does a `K = 1` or `K = 2` horizon miss errors that take `8` or more autoregressive steps to amplify, and which corrector mode sends VJP gradients backward across multiple solver steps?",
        check: (sim, p) => {
          ensureSim010(sim, p);
          return String(p.solMode) === "sol" && Number(p.unrollK) >= 8 && sim.solRes.finalMae < sim.solRes.coarseFinalMae;
        },
        progressText: (sim, p) => {
          ensureSim010(sim, p);
          return `K=${Math.round(Number(p.unrollK))}, Ratio=${sim.solRes.maeReductionRatio.toFixed(2)}x`;
        }
      },
      whyExplanation:
        "You just refuted both reviewer claims. Unrolling across a multi-step differentiable horizon ($K \\ge 8$) sends exact VJP credit backward through $\\mathcal{P}_s$, penalizing corrections that amplify downstream instead of greedily fitting clean 1-step pairs. Because the `3`-parameter stencil acts locally on spatial differences, it is translation-equivariant and tracks shifted waves zero-shot without retraining. The honest engineering tradeoff: longer unroll horizons increase activation memory (requiring checkpointing) and can explode on chaotic flows, which Lab `0.12` addresses.",
      takeaway: "Multi-step differentiable unrolling exposes neural correctors to their own rollout feedback, curing drift while generalizing across shifted waves.",
      formalization: {
        label: "Multi-Step Unrolled VJP Objective",
        formula: "\\frac{\\partial \\mathcal{L}}{\\partial \\theta} = \\sum_{t=1}^{K} \\frac{\\partial \\mathcal{L}_t}{\\partial \\mathbf{s}_t} \\left(\\prod_{j=t}^{1} \\frac{\\partial \\mathcal{P}_s}{\\partial \\tilde{\\mathbf{s}}_{j-1}}\\right) \\frac{\\partial \\mathcal{C}_\\theta}{\\partial \\theta}",
        note: "Implicit linear solves (such as Poisson pressure projection via Conjugate Gradient) reuse their self-adjoint operator via the Implicit Function Theorem instead of backpropagating internal solver iterations.",
        citations: ["um2020sol", "tompson2017"]
      },
      microCheck: {
        question: "Two identical `3`-parameter local stencils are trained on the same Burgers data: `PRE` trains on clean `K = 1` pairs, while `SOL` trains through $K = 8$ unrolled solver steps. Why does `SOL` stay stable at rollout step `20` where `PRE` drifts?",
        options: [
          "SOL backpropagates exact VJPs through $K$ coupled solver steps, exposing the corrector to its own slightly perturbed rollout states and penalizing error-amplifying updates.",
          "SOL removes the coarse solver $\\mathcal{P}_s$ during inference so grid truncation error disappears.",
          "SOL increases physical viscosity $\\nu$ dynamically whenever rollout MAE climbs.",
          "SOL optimizes collocation residuals at random $(x, t)$ points instead of matching fine trajectories."
        ],
        correctIndex: 0,
        hint: "How do the states `PRE` sees during offline `K = 1` training differ from the self-perturbed states it must correct at rollout step $t = 15$?",
        explanation:
          "`PRE` trains exclusively on pristine fine-grid states, so tiny step-1 errors push step 2 off-manifold and amplify across `24` steps. `SOL` embeds $\\mathcal{C}_\\theta$ inside $K$ unrolled differentiable solver steps, exposing it to its own rollout distribution and penalizing unstable feedback."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab010-q1",
      title: "Trivial PINN Collapse",
      question: "After raising $\\alpha_{\\text{PDE}} / \\alpha_{\\text{BC}}$ by `30x` on a homogeneous Burgers PINN, a teammate sees interior residual $|R| \\approx 0.002$ and declares the physics solved. What is the flaw in their conclusion?",
      options: [
        "Automatic differentiation systematically underestimates second derivatives $\\partial_{xx} u$ near wall boundaries.",
        "The trivial flat field $u(x, t) \\equiv 0$ satisfies the homogeneous Burgers PDE with exact zero residual, so tiny $|R|$ can hide complete wave collapse when $\\alpha_{\\text{BC}}$ is overpowered.",
        "A residual of `0.002` always violates the explicit CFL stability condition on uniform grids.",
        "Raising $\\alpha_{\\text{PDE}}$ turns off the coarse solver's Lax-Friedrichs advection term."
      ],
      correctIndex: 1,
      hint: "What PDE residual $|R|$ does $u(x, t) \\equiv 0$ achieve, and why is checking $|R|$ alone insufficient without checking boundary/initial error?",
      explanation:
        "Because $u \\equiv 0$ makes $\\partial_t u$, $u\\,\\partial_x u$, and $\\nu\\,\\partial_{xx} u$ vanish identically, an oversized $\\alpha_{\\text{PDE}}$ drives gradient descent into the trivial zero basin while reporting tiny $|R|$. Validating a PINN always requires checking both boundary/initial anchors and interior residuals.",
      presetPatch: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 110, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1]
    },
    {
      id: "lab010-q2",
      title: "Autodiff vs. Discrete Stencils",
      question: "How do grid-based finite-difference stencil physics losses (Variant 1) and continuous autodiff coordinate-MLP losses (Variant 2) trade off when evaluating second-order PDE residuals?",
      options: [
        "Finite-difference stencils are mesh-free, whereas coordinate MLPs require a fixed Cartesian grid spacing.",
        "Finite-difference stencils compute exact continuous derivatives with zero truncation error, whereas autodiff introduces $O(\\Delta x^2)$ bias.",
        "Finite-difference stencils evaluate fast grid differences tied to mesh resolution and truncation error, whereas autodiff differentiates continuous $u_\\theta(x, t)$ mesh-free at higher higher-order backprop cost.",
        "Both variants require solving an implicit Conjugate Gradient pressure system on every collocation step."
      ],
      correctIndex: 2,
      hint: "Contrast how spatial derivatives $\\partial_x u$ and $\\partial_{xx} u$ are computed on a fixed grid array versus a continuous coordinate MLP $u_\\theta(x, t)$?",
      explanation:
        "Variant 1 applies finite-difference stencils directly over grid arrays (fast and GPU-friendly, yet bounded by grid spacing $\\Delta x$ and truncation error), whereas Variant 2 applies reverse-over-reverse autodiff to continuous $u_\\theta(x, t)$ (mesh-free, yet costlier per second derivative).",
      presetPatch: { alphaBc: 1.4, alphaPde: 0.9, pinnIters: 110, shiftXc: 0, pinnVariant: "stencil" },
      canvasStage: "pinn",
      hudIndices: [0, 1]
    },
    {
      id: "lab010-q3",
      title: "Coarse Solver Smearing Scaling",
      question: "On this lab's 1D Burgers wave, both $N = 24$ (orange) and $N = 96$ (black) use the exact same physical viscosity $\\nu$, yet the orange crest flattens much faster. If you double coarse resolution from $N = 24$ to $N = 48$, how does the leading artificial diffusion $\\nu_{\\mathrm{num}} \\propto |u|\\Delta x / 2$ change?",
      options: [
        "It stays identical because peak flattening is caused by real physical fluid viscosity $\\nu$.",
        "It drops by roughly half, because artificial numerical diffusion is a discretization artifact proportional to cell width $\\Delta x$.",
        "It doubles because twice as many cells trigger twice as many Dirichlet wall reflections.",
        "It drops instantly to zero as soon as $N > 32$."
      ],
      correctIndex: 1,
      hint: "How does doubling grid cell count $N \\to 2N$ on a fixed `2`-meter trough change cell spacing $\\Delta x$ inside $\\nu_{\\mathrm{num}} \\propto |u|\\Delta x / 2$?",
      explanation:
        "The extra peak smearing on $N = 24$ is a numerical discretization artifact, not physical friction. Doubling $N$ halves cell spacing $\\Delta x$, cutting leading upwind/Lax-Friedrichs numerical diffusion $\\nu_{\\mathrm{num}} \\propto |u|\\Delta x / 2$ roughly in half.",
      presetPatch: { solMode: "sol", unrollK: 1, shiftXc: 0 },
      canvasStage: "coarse-only",
      hudIndices: [2]
    },
    {
      id: "lab010-q4",
      title: "Implicit Function Theorem Adjoint",
      question: "A 3D incompressible fluid step runs `50` Conjugate Gradient (CG) iterations to solve the symmetric Poisson system $A p = b$. Why do differentiable physics engines apply the Implicit Function Theorem instead of backpropagating through all `50` CG iterates?",
      options: [
        "Because linear systems $A p = b$ have no well-defined Jacobian $\\partial p / \\partial b$.",
        "Because backpropagating through CG iterates violates mass conservation during the forward pass.",
        "Because CG diverges mathematically whenever reverse-mode gradients are enabled.",
        "Because unrolling `50` iterates wastes activation memory and accumulates drift, whereas the IFT computes exact gradients via one direct adjoint solve $A \\lambda = \\partial \\mathcal{L}/\\partial p$."
      ],
      correctIndex: 3,
      hint: "What happens to GPU activation memory if you tape `50` inner iterates, and what does symmetry $A^T = A$ let the Implicit Function Theorem reuse on the backward pass?",
      explanation:
        "Recording `50` internal CG iterations multiplies activation VRAM by `50x` and accumulates numerical drift. By the Implicit Function Theorem, $\\partial \\mathcal{L}/\\partial b = A^{-T}(\\partial \\mathcal{L}/\\partial p)$, and because the discrete Laplacian is symmetric ($A^T = A$), one forward-style linear solve delivers the exact adjoint.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.25 },
      canvasStage: "sol",
      hudIndices: [2, 3]
    },
    {
      id: "lab010-q5",
      title: "Why Local SOL Generalizes Across Shifts",
      question: "Shifting the starting wave to $x_c = +0.35\\,\\mathrm{m}$ broke the un-retrained PINN while leaving the `3`-parameter unrolled `SOL` corrector accurate. What structural property explains this contrast?",
      options: [
        "SOL learns a local, translation-equivariant residual fix inside a physical stepper $\\mathcal{P}_s$ that transports any shifted input wave, whereas the single-instance PINN memorized one $(x, t)$ surface.",
        "SOL embeds the shift coordinate $x_c$ directly into the Burgers PDE viscosity $\\nu$.",
        "Coordinate MLPs are mathematically incapable of representing nonzero velocity on the positive half-axis $x > 0$.",
        "Unrolling $K \\ge 8$ steps erases sensitivity to the initial condition $u_0$ completely."
      ],
      correctIndex: 0,
      hint: "Compare the inputs each model reads: raw coordinates $(x, t)$ memorized for $x_c = 0$, versus local spatial differences fed into $\\mathcal{P}_s(s_t + \\mathcal{C}_\\theta(s_t))$?",
      explanation:
        "The single-instance PINN encoded one static curve anchored at $x_c = 0$ inside weights $\\theta^*$. The `SOL` stencil acts only on local neighbor differences inside $\\mathcal{P}_s$, so shifting the input wave shifts both physical transport and local truncation correction equivariantly.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.35 },
      canvasStage: "sol",
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-010-intro-1",
      slideIds: ["intro-0-overview", "intro-1-wave-blur"],
      title: "Modified Equation Analysis, Cell Peclet Number & Numerical Diffusion",
      category: "theory",
      markdown:
        "Expanding first-order upwind or Lax-Friedrichs advection of 1D Burgers in a Taylor series yields the **modified equation** $\\partial_t u + u\\partial_x u = (\\nu + \\nu_{\\mathrm{num}})\\partial_{xx} u + \\mathcal{O}(\\Delta x^2)$ with leading artificial viscosity $\\nu_{\\mathrm{num}} = \\frac{|u|\\Delta x}{2}(1 - \\mathrm{CFL})$ [@thuerey2021pbdl]. Whenever the cell Peclet number $\\mathrm{Pe}_\\Delta = |u|\\Delta x / \\nu > 2$, centered schemes spawn spurious dispersive wiggles while upwind schemes inject $\\nu_{\\mathrm{num}} > \\nu$, smearing crests purely from coarse $\\Delta x$.",
      formula: "\\partial_t u + u\\,\\partial_x u = \\big(\\nu + \\nu_{\\mathrm{num}}(\\Delta x)\\big)\\,\\partial_{xx} u + \\mathcal{O}(\\Delta x^2), \\qquad \\nu_{\\mathrm{num}} = \\frac{|u|\\Delta x}{2}(1 - \\mathrm{CFL})",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-010-intro-2",
      slideId: "intro-2-pinn-collocation",
      title: "NTK Spectral Stiffness & Gradient Cosine Conflict in PINNs",
      category: "theory",
      markdown:
        "Raissi et al. [@raissi2019pinn] minimize soft boundary and interior collocation residuals via reverse-mode autodiff. Under Neural Tangent Kernel (NTK) analysis, differentiating a field twice for $\\partial_{xx} u_\\theta$ scales spatial mode eigenvalues by $k^4$ relative to Dirichlet boundary terms, creating severe multi-scale stiffness [@thuerey2021pbdl]. Consequently, $g_{\\mathrm{BC}}$ and $g_{\\mathrm{PDE}}$ routinely point into opposite half-spaces ($\\cos(g_{\\mathrm{BC}}, g_{\\mathrm{PDE}}) < 0$), stalling convergence unless weights are dynamically re-balanced by gradient norms or NTK traces.",
      formula: "\\cos(g_{\\text{BC}}, g_{\\text{PDE}}) = \\frac{\\langle \\nabla_\\theta \\mathcal{L}_{\\text{BC}},\\; \\nabla_\\theta \\mathcal{L}_{\\text{PDE}} \\rangle}{\\|\\nabla_\\theta \\mathcal{L}_{\\text{BC}}\\|\\,\\|\\nabla_\\theta \\mathcal{L}_{\\text{PDE}}\\|}",
      citations: ["raissi2019pinn", "thuerey2021pbdl"]
    },
    {
      id: "dd-010-intro-3",
      slideId: "intro-3-pinn-shift",
      title: "Single-Instance Optimization vs. Amortized Operator Learning",
      category: "architecture",
      markdown:
        "A vanilla PINN functions as a neural BVP solver rather than an amortized surrogate: its converged parameters $\\theta^*(u_0)$ encode a single solution surface without taking $u_0$ as a runtime input [@thuerey2021pbdl]. Achieving zero-shot transfer across initial conditions requires either operator architectures that map input functions $u_0 \\mapsto u(\\cdot, t)$ (such as FNO or DeepONet, trading upfront dataset generation for fast inference) or embedding a local learned residual inside a discrete time-stepping solver [@um2020sol].",
      formula: "\\theta^*(u_0) = \\arg\\min_\\theta \\mathcal{L}_{\\text{PINN}}(\\theta; u_0) \\implies u_{\\theta^*(u_0)}(x, t) \\neq \\mathcal{P}^t(u_0^{\\text{new}})",
      citations: ["thuerey2021pbdl", "um2020sol"]
    },
    {
      id: "dd-010-intro-4",
      slideId: "intro-4-sol-loop",
      title: "DP vs. PINN Tradeoffs & Binomial Memory Checkpointing",
      category: "systems",
      markdown:
        "On 1D Burgers benchmarks in Thuerey et al. [@thuerey2021pbdl], Differentiable Physics achieves roughly **3x lower error** (MAE `0.0638` vs `0.1930` for soft-residual PINNs) because exact discrete VJPs propagate credit cleanly through time without BC/PDE weight conflict. The systems cost of unrolling $K$ steps is $O(K N)$ activation VRAM to cache intermediate states for reverse-mode backprop; production engines like PhiFlow [@holl2024phiflow] apply binomial checkpointing (Revolve), trading $O(\\log K)$ recomputation passes for $O(\\log K)$ memory.",
      formula: "v^T J_{\\mathcal{P}} \\;\\equiv\\; \\mathrm{VJP}(\\mathcal{P}, u, v), \\qquad \\mathrm{Mem}_{\\mathrm{ckpt}}(K) = \\mathcal{O}(N\\log K)",
      citations: ["thuerey2021pbdl", "raissi2019pinn", "holl2024phiflow"]
    },
    {
      id: "dd-010-step-1",
      slideId: "step-1-pinn-balance",
      title: "Null-Space Collapse & Reverse-Over-Reverse Autodiff Cost",
      category: "theory",
      markdown:
        "Every homogeneous PDE $\\mathcal{N}[u] = 0$ contains $u \\equiv 0$ in its null space, so $\\alpha_{\\mathrm{PDE}} / \\alpha_{\\mathrm{BC}} \\to \\infty$ collapses soft optimization onto the trivial zero field [@raissi2019pinn; @thuerey2021pbdl]. Computing exact $\\partial_{xx} u_\\theta$ via autodiff (Variant 2) builds a higher-order reverse-over-reverse computational graph, multiplying per-step FLOPs and memory compared to discrete finite-difference stencils (Variant 1), which run fast on grid tensors yet inherit $O(\\Delta x^2)$ truncation error.",
      formula: "\\mathcal{N}[0] = 0 \\implies \\lim_{\\alpha_{\\text{PDE}}/\\alpha_{\\text{BC}} \\to \\infty} \\arg\\min_\\theta \\mathcal{L}_{\\text{PINN}}(\\theta) \\to u_\\theta \\equiv 0",
      citations: ["raissi2019pinn", "thuerey2021pbdl"]
    },
    {
      id: "dd-010-step-2",
      slideId: "step-2-pinn-generalization",
      title: "Translation Equivariance & Boundary-Symmetry Breaking",
      category: "architecture",
      markdown:
        "Because a coordinate MLP ingests absolute position $x$, translating the initial wave by $x_c$ moves steep gradients into coordinate regions where the network's hidden activations were never trained [@thuerey2021pbdl]. Local convolutional or stencil correctors operate purely on spatial differences $u_{i+1} - u_i$, giving exact discrete translation equivariance $C_\\theta(T_{x_c} u) = T_{x_c} C_\\theta(u)$ in the interior [@um2020sol]. Note the boundary subtlety: fixed walls at $x = \\pm 1$ break global translation symmetry, so real CFD correctors pass signed wall-distance masks alongside local stencils.",
      formula: "\\mathcal{C}_\\theta\\!\\left(T_{x_c} u\\right) = T_{x_c}\\, \\mathcal{C}_\\theta(u), \\qquad (T_{x_c} u)(x) = u(x - x_c)",
      citations: ["thuerey2021pbdl", "um2020sol"]
    },
    {
      id: "dd-010-bridge-3",
      slideId: "bridge-010-sol",
      title: "Autoregressive Exposure Bias & Linearized Error Amplification",
      category: "theory",
      markdown:
        "Offline `PRE` trains only on clean fine-grid snapshots $s_t^*$. During multi-step rollout, feeding $\\hat{s}_t = s_t^* + \\epsilon_t$ back into the next step propagates errors via the linearized recurrence $\\epsilon_{t+1} \\approx J_{\\mathrm{eff}} \\epsilon_t + \\delta_{\\mathrm{trunc}}$, where $J_{\\mathrm{eff}} = (\\partial \\mathcal{P}_s / \\partial \\tilde{s})(I + \\partial \\mathcal{C}_\\theta / \\partial s)$ [@um2020sol; @list2025unrolled]. Whenever the spectral radius $\\rho(J_{\\mathrm{eff}}) > 1$, tiny errors amplify geometrically; heuristic noise injection approximates this manifold shift imperfectly compared to exact unrolled gradients.",
      formula: "\\epsilon_{t+1} \\approx \\frac{\\partial \\mathcal{P}_s}{\\partial \\tilde{s}} \\left(I + \\frac{\\partial \\mathcal{C}_\\theta}{\\partial s}\\right)\\epsilon_t + \\delta_{\\text{trunc}}",
      citations: ["um2020sol", "list2025unrolled"]
    },
    {
      id: "dd-010-step-3",
      slideId: "step-3-non-pre-drift",
      title: "Optimal Residual Corrector & Non-Commutativity of Restriction",
      category: "architecture",
      markdown:
        "Let $\\mathcal{R}$ denote restriction from fine ($N = 96$) to coarse ($N = 24$) grids. Because coarse discretization does not commute with nonlinear fine evolution ($\\mathcal{P}_s(\\mathcal{R}(s^{\\mathrm{fine}})) \\neq \\mathcal{R}(\\mathcal{P}_f(s^{\\mathrm{fine}}))$), the ideal one-step corrector must invert the coarse solver's local error: $\\mathcal{C}^*(s_t) = \\mathcal{P}_s^{-1}(\\mathcal{R}(\\mathcal{P}_f(s_t^{\\mathrm{fine}}))) - s_t$ [@um2020sol; @tompson2017]. Keeping $\\mathcal{P}_s$ in the loop preserves advection and wall constraints immediately, yet `PRE` ignores how $\\mathcal{C}_\\theta$ perturbs multi-step trajectories.",
      formula: "\\mathcal{C}^*(s_t) = \\mathcal{P}_s^{-1}\\!\\big(\\mathcal{R}(\\mathcal{P}_f(s_t^{\\text{fine}}))\\big) - s_t",
      citations: ["um2020sol", "tompson2017"]
    },
    {
      id: "dd-010-bridge-4",
      slideId: "bridge-010-unroll",
      title: "Implicit Function Theorem Adjoints, Non-Symmetry & Solver Tolerance",
      category: "systems",
      markdown:
        "In incompressible Navier-Stokes solvers, each time step solves $A p = b$ via `30` to `100` Conjugate Gradient iterations [@tompson2017; @holl2024phiflow]. Applying the Implicit Function Theorem to $F(p, b) = A p - b = 0$ gives the exact adjoint via one linear solve $A^T \\lambda = \\partial \\mathcal{L}/\\partial p$; because the discrete Poisson Laplacian is symmetric ($A^T = A$), the forward solver reuses directly. Two subtle edge cases matter in practice: non-symmetric advection-diffusion operators require a transpose solve ($A^T \\neq A$, e.g., GMRES), and loose forward CG tolerances inject gradient bias into the adjoint.",
      formula: "A p = b \\implies \\frac{\\partial \\mathcal{L}}{\\partial b} = A^{-T}\\frac{\\partial \\mathcal{L}}{\\partial p} = A^{-1}\\frac{\\partial \\mathcal{L}}{\\partial p}",
      citations: ["tompson2017", "holl2024phiflow"]
    },
    {
      id: "dd-010-step-4",
      slideId: "step-4-sol-unroll",
      title: "Unroll Curriculum, Long-Rollout Stability & Wake Benchmarks",
      category: "architecture",
      markdown:
        "Um et al. [@um2020sol] embedded a `~47k`-parameter ResNet corrector inside a coarse fluid solver and cut `100`-step Navier-Stokes wake $L_2$ error by **5x to 6x** (`0.1086` down to `0.0312`) while matching reference vortex shedding. List et al. [@list2025unrolled] show why unrolled training benefits from a horizon curriculum (`K = 1` to `4` to `16`): starting immediately at huge $K$ can yield noisy initial Jacobians through an untrained corrector, whereas ramping $K$ progressively stabilizes gradients and outperforms detached pushforward training on transient flows [@holl2024phiflow].",
      formula: "\\mathcal{L}_{\\mathrm{SOL}}(\\theta) = \\sum_{t=1}^{K} \\left\\|\\mathcal{P}_s\\!\\big(\\hat{s}_{t-1} + \\mathcal{C}_\\theta(\\hat{s}_{t-1})\\big) - s_t^*\\right\\|_2^2",
      citations: ["um2020sol", "list2025unrolled", "holl2024phiflow"]
    }
  ],
  initSim(params): Lab010Sim {
    const shiftXc = clamp(Number(params.shiftXc ?? 0), -0.4, 0.4);
    const sim: Lab010Sim = {
      probeTimeIdx: 16,
      shiftXc,
      pinnRes: solveBurgersPinn({ alphaBc: 1, alphaPde: 1, iters: 80, shiftXc, variant: "autodiff" }),
      solRes: evaluateSolBurgers({ mode: "pre", unrollK: 2, shiftXc }),
      lastKey: ""
    };
    ensureSim010(sim, params);
    return sim;
  },
  getHud(sim, params): HudMetric[] {
    ensureSim010(sim, params);
    const isSol = String(params.solMode) === "sol";
    return [
      { label: "PINN BC Err", value: sim.pinnRes.bcError.toFixed(3), tone: sim.pinnRes.bcError < 0.08 ? "green" : "amber" },
      { label: "PINN PDE |R|", value: sim.pinnRes.pdeResidual.toFixed(3), tone: sim.pinnRes.pdeResidual < 0.35 ? "blue" : "orange" },
      { label: "SOL/PRE MAE", value: sim.solRes.finalMae.toFixed(3), tone: isSol && sim.solRes.finalMae < sim.solRes.coarseFinalMae ? "green" : "red" },
      { label: "vs. Coarse", value: `${sim.solRes.maeReductionRatio.toFixed(2)}×`, tone: sim.solRes.maeReductionRatio > 1.2 ? "green" : "ink" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = String(state.canvasStage ?? "pinn");
    const panels = computeResponsiveTwoPanels(safe, true, stage !== "coarse-only", {
      pad: 14,
      gap: 12,
      leftFrac: 0.5
    });
    const inner = drawPanelFrameRect(panels.left);
    const narrow = inner.w < 340;
    const padL = narrow ? 30 : 38;
    const padT = narrow ? 14 : 8;
    if (stage === "coarse-only") {
      return [];
    }
    if (stage === "sol") {
      const pw = Math.max(40, inner.w - (narrow ? 30 : 36) - 10);
      const px = inner.x + (narrow ? 30 : 36) + ((clamp(state.sim.shiftXc, -0.4, 0.4) + 1) * 0.5) * pw;
      const py = inner.y + 22 + Math.max(40, inner.h - 46) * 0.48;
      return [{ id: "wave-shift", x: px, y: py, radius: 11, label: "Shift x_c" }];
    }
    const ph = Math.max(40, inner.h - padT - 24);
    const py = inner.y + padT + ((state.sim.pinnRes.nt - 1 - state.sim.probeTimeIdx) / (state.sim.pinnRes.nt - 1)) * ph;
    return [{ id: "time-slice", x: inner.x + padL + Math.max(40, inner.w - padL - 10) * 0.72, y: py, radius: 11, label: "Time t" }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab010Sim) {
    const stage = ctx.params ? undefined : undefined;
    void stage;
    const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 14, gap: 12, leftFrac: 0.5 });
    const inner = drawPanelFrameRect(panels.left);
    const narrow = inner.w < 340;
    if (handleId === "time-slice") {
      const padT = narrow ? 14 : 8;
      const ph = Math.max(40, inner.h - padT - 24);
      const frac = 1 - clamp((ctx.y - (inner.y + padT)) / ph, 0, 1);
      sim.probeTimeIdx = Math.round(frac * (sim.pinnRes.nt - 1));
    } else if (handleId === "wave-shift") {
      const padL = narrow ? 30 : 36;
      const pw = Math.max(40, inner.w - padL - 10);
      const xWorld = ((ctx.x - (inner.x + padL)) / pw) * 2 - 1;
      sim.shiftXc = clamp(Math.round(xWorld * 20) / 20, -0.4, 0.4);
      sim.lastKey = "";
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab010Sim>) {
    ensureSim010(state.sim, state.params);
    const stage = String(state.canvasStage ?? (state.mode === "sandbox" ? "sol" : "pinn"));
    const panels = computeResponsiveTwoPanels(safe, true, stage !== "coarse-only", {
      pad: 14,
      gap: 12,
      leftFrac: 0.5
    });
    const tIdx = clamp(state.sim.probeTimeIdx, 0, state.sim.pinnRes.nt - 1);
    const leftBounds = drawPanelFrameRect(panels.left);

    if (stage === "coarse-only") {
      const sIdx = Math.min(state.sim.solRes.nSteps, Math.max(0, tIdx));
      drawProfilePlot(
        ctx,
        toSafeRect(panels.left, safe),
        state.sim.solRes.xGrid,
        [
          { values: state.sim.solRes.uRef[sIdx], color: PALETTE.ink, label: "Fine N=96", dash: [5, 4], width: 2.2 },
          { values: state.sim.solRes.uCoarse[sIdx], color: PALETTE.orange, label: "Coarse N=24", width: 2.4 }
        ],
        `1D Burgers Wave at Step ${sIdx} / ${state.sim.solRes.nSteps}`,
        "Fine N=96 vs Coarse N=24",
        PALETTE.orange
      );
      return;
    }

    if (stage === "pinn") {
      drawHeatmap(
        ctx,
        toSafeRect(panels.left, safe),
        state.sim.pinnRes.residualGrid,
        "PINN Space-Time PDE Residual |R(x, t)|",
        `${String(state.params.pinnVariant).toUpperCase()}`,
        PALETTE.purple,
        tIdx
      );
      drawProfilePlot(
        ctx,
        toSafeRect(panels.right, safe),
        state.sim.pinnRes.xGrid,
        [
          { values: state.sim.pinnRes.uRef[tIdx], color: PALETTE.ink, label: "Fine Ref", dash: [5, 4], width: 2.0 },
          { values: state.sim.pinnRes.uPred[tIdx], color: PALETTE.green, label: "PINN", width: 2.4 }
        ],
        `Slice at t = ${state.sim.pinnRes.tGrid[tIdx].toFixed(2)} s`,
        `cos(g_BC, g_PDE) = ${state.sim.pinnRes.gradCosine.toFixed(2)}`,
        PALETTE.green
      );
      const handles = this.getHandles?.(safe, state) ?? [];
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue,
          bounds: leftBounds
        });
      }
      if (panels.left.h >= 210) {
        drawBadge(
          ctx,
          state.sim.shiftXc >= 0.2 ? "Un-retrained PINN OOD!" : "Drag white line in time",
          panels.left.x + panels.left.w * 0.52,
          panels.left.y + panels.left.h - 46,
          state.sim.shiftXc >= 0.2 ? PALETTE.red : PALETTE.purple,
          { bounds: leftBounds }
        );
      }
    } else {
      const sMode = String(state.params.solMode ?? "sol");
      const sIdx = Math.min(state.sim.solRes.nSteps, Math.max(0, tIdx));
      drawProfilePlot(
        ctx,
        toSafeRect(panels.left, safe),
        state.sim.solRes.xGrid,
        [
          { values: state.sim.solRes.uRef[sIdx], color: PALETTE.ink, label: "Fine N=96", dash: [5, 4], width: 2.0 },
          { values: state.sim.solRes.uCoarse[sIdx], color: PALETTE.orange, label: "Coarse N=24", width: 2.0 },
          {
            values: state.sim.solRes.uPred[sIdx],
            color: sMode === "sol" ? PALETTE.green : PALETTE.red,
            label: sMode.toUpperCase(),
            width: 2.5
          }
        ],
        `1D Burgers Wave at Step ${sIdx} / ${state.sim.solRes.nSteps}`,
        `x_c = ${state.sim.shiftXc.toFixed(2)} m`,
        PALETTE.blue
      );
      drawErrorGrowthPlot(
        ctx,
        toSafeRect(panels.right, safe),
        state.sim.solRes.coarseMaeByStep,
        state.sim.solRes.predMaeByStep,
        sIdx,
        sMode,
        state.sim.solRes.maeReductionRatio
      );
      const handles = this.getHandles?.(safe, state) ?? [];
      for (const h of handles) {
        drawDragHandle(ctx, h, {
          active: state.activeHandle === h.id,
          hovered: state.hoveredHandle === h.id,
          accent: isHandleFocused(state, h.id) ? PALETTE.purple : PALETTE.blue,
          bounds: leftBounds
        });
      }
    }
  },
  Inspector: Lab010Inspector
};

function drawPanelFrameRect(box: { x: number; y: number; w: number; h: number }): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH || isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 38 : 34;
  return {
    x: box.x + pad,
    y: box.y + headerH,
    w: Math.max(20, box.w - pad * 2),
    h: Math.max(20, box.h - headerH - pad),
    cx: box.x + box.w * 0.5,
    cy: box.y + headerH + Math.max(20, box.h - headerH - pad) * 0.5,
    fullW: box.w,
    fullH: box.h
  };
}

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return {
    x: box.x,
    y: box.y,
    w: box.w,
    h: box.h,
    cx: box.x + box.w * 0.5,
    cy: box.y + box.h * 0.5,
    fullW: root.fullW,
    fullH: root.fullH
  };
}
