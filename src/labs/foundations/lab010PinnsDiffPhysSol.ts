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
      id: "intro-1-wave-blur",
      kicker: "PDE Integration Choices",
      title: "Why Coarse Waves Smear Out Before Shock Time",
      body: "Imagine pushing a sharp crest of water down a narrow trough: the wave evolves under the **1D viscous Burgers equation** (`∂u/∂t + u ∂u/∂x − ν ∂²u/∂x² = 0`), combining time change (`∂u/∂t`), nonlinear steepening where taller water runs faster (`u ∂u/∂x`), and physical friction smoothing (`−ν ∂²u/∂x²`). On screen right now, dashed black shows the **fine reference simulation** (`N = 96` cells) while orange shows a cheap **coarse solver** (`N = 24` cells). Coarse cells add artificial numerical diffusion (**truncation error**) that flattens the sharp peak.",
      callout: "Only Fine N=96 and Coarse N=24 are shown here: orange peak loss is numerical coarse-grid smearing, not physical viscosity.",
      presetPatch: { solMode: "sol", unrollK: 1, shiftXc: 0, alphaBc: 1.0, alphaPde: 1.0, pinnIters: 100, pinnVariant: "autodiff" },
      canvasStage: "coarse-only",
      hudIndices: [2],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-pinn-collocation",
      kicker: "Soft Constraints",
      title: "Approach 1: Soft Physics Penalties (PINNs)",
      body: "One way to inject physics into deep learning is a **Physics-Informed Neural Network (`PINN`)**: a neural field `u_θ(x, t)` trained at scattered space-time test dots (**collocation** points) weighted by `α_PDE`, plus pinned wall boundaries (`BC` at `x = ±1`) and starting wave (`IC` at `t = 0`) weighted by `α_BC`. The left heatmap colors PDE residual `|R(x, t)|` (bright yellow = broken physics), while the **white horizontal dashed line** picks the time slice plotted on the right. Notice `cos(g_BC, g_PDE)`: `+1` means both losses align, while `< 0` means a **tug-of-war**.",
      callout: "A PINN minimizes two competing soft losses at once: BC/IC fit and interior Burgers PDE residual.",
      presetPatch: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 40, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-pinn-shift",
      kicker: "Generalization Limit",
      title: "The Catch: Single-Instance PINNs Break When Waves Shift",
      body: "Because a standard PINN bakes one specific starting wave and boundary straight into its weights `θ`, moving the starting pulse sideways by `shift x_c = +0.35 m` pushes the wave **Out-of-Distribution (`OOD`)** relative to what the network memorized! On the right profile chart, green (un-retrained PINN stuck at `x_c = 0`) splits sharply away from dashed black (the true shifted wave). Changing initial conditions forces a standard PINN to retrain from scratch.",
      callout: "Notice the red OOD badge: soft collocation fits one trajectory fast, not a whole family of shifted flows.",
      presetPatch: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 120, shiftXc: 0.35, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-sol-loop",
      kicker: "Differentiable Physics",
      title: "Approach 2: Keeping the Coarse Solver Inside the Loop (SOL)",
      body: "**Differentiable Physics (`DP`)** keeps the coarse Burgers stepper `P_s` inside the forward pass and sends exact **reverse-mode Vector-Jacobian Product (`VJP`)** gradients backward through time. **Solver-in-the-Loop (`SOL`)** places a tiny `3`-parameter stencil corrector `C_θ` inside each coarse step (`s_{t+1} = P_s(s_t + C_θ(s_t))`) and unrolls `K` steps during training. On the right plot (`Autoregressive Error vs. Time Step`), green `SOL` keeps error far below coarse orange (check the Reduction ratio) even on shifted waves.",
      callout: "Keeping P_s inside the loop lets C_θ cancel coarse truncation error cleanly across shifted initial waves.",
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
      body: "Both panels show our attempt to fit one Burgers wave using soft penalties: the left heatmap colors PDE violation `|R(x, t)|`, and the right plot slices the wave at the white dashed `Time t` line (drag that handle vertically to watch the wave steepen). Notice the right subtitle `cos(g_BC, g_PDE)`: negative values signal a **gradient tug-of-war**, pulling weights in opposite directions! Because flat `u = 0` everywhere trivially satisfies the Burgers equation (`0 + 0 − 0 = 0`), setting `α_PDE = 3.6` vs `α_BC = 0.1` crushes the green PINN flat to zero. Raise `α_BC ≥ 1.2` and lower `α_PDE ≤ 1.2` (and compare `Autodiff` Variant 2, exact derivatives of a continuous field `u_θ(x, t)`, vs `FD Stencil` Variant 1, finite differences on a fixed grid).",
      tryPrompt: "Raise α_BC >= 1.2 and lower α_PDE <= 1.2 (and drag Time t vertically) until BC error and MAE drop.",
      presetPatch: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 110, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      focusHandles: ["time-slice"],
      hudIndices: [0, 1],
      visibleControls: ["alphaBc", "alphaPde", "pinnIters", "pinnVariant"],
      showInspectorInGuided: true,
      goal: {
        prompt: "Balance weights so BC/IC error < 0.08 and trajectory MAE < 0.12",
        check: (sim, p) => {
          ensureSim010(sim, p);
          return sim.pinnRes.bcError < 0.08 && sim.pinnRes.trajMae < 0.12;
        },
        progressText: (sim, p) => {
          ensureSim010(sim, p);
          return `BC=${sim.pinnRes.bcError.toFixed(3)}, MAE=${sim.pinnRes.trajMae.toFixed(3)}, cos=${sim.pinnRes.gradCosine.toFixed(2)}`;
        }
      },
      whyExplanation:
        "Because every homogeneous PDE has trivial solutions such as `u = 0`, an oversized PDE residual weight creates a gradient tug-of-war (negative cos(g_BC, g_PDE)) that crushes the wave flat. Balanced weights let boundary anchors and interior physics descend together, shrinking both BC error and the residual heatmap.",
      takeaway: "Soft PINN penalties must balance BC/IC anchors against PDE residuals to avoid collapsing toward trivial flat solutions.",
      formalization: {
        label: "PINN Multi-Objective Soft Loss",
        formula: "\\mathcal{L}_{\\text{PINN}}(\\theta) = \\alpha_{\\text{BC}} \\|u_\\theta - u_0\\|_{\\Gamma}^2 + \\alpha_{\\text{PDE}} \\|\\partial_t u_\\theta + u_\\theta \\partial_x u_\\theta - \\nu \\partial_{xx} u_\\theta\\|_{\\Omega}^2",
        note: "Compares Variant 2 (mesh-free autodiff coordinate MLP) against Variant 1 (fixed-grid finite-difference stencils).",
        citations: ["raissi2019pinn", "thuerey2021pbdl"]
      }
    },
    {
      id: "step-2-pinn-generalization",
      title: "Test Single-Instance Generalization Under IC Shift",
      body: "In Step 1, you tuned weights until the PINN matched the wave centered at `x_c = 0.00 m`. Now test a core hypothesis: did the tuned PINN learn a general Burgers physics operator, or did it memorize one curve at `x_c = 0`? Standard PINNs bake one `(IC, BC)` pair straight into weights `θ`. Move the **Shift Wave IC (`x_c`)** slider to at least `+0.25 m` and watch the un-retrained green PINN split apart from the black reference wave.",
      tryPrompt: "Move the Shift Wave IC (x_c) slider to >= +0.25 m to test single-instance PINN generalization.",
      presetPatch: { alphaBc: 1.4, alphaPde: 0.9, pinnIters: 120, shiftXc: 0.0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      focusHandles: ["time-slice"],
      hudIndices: [0, 1],
      visibleControls: ["shiftXc", "pinnVariant"],
      goal: {
        prompt: "Shift x_c to >= +0.25 m and observe Trajectory MAE > 0.14",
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
        "Even with a perfectly tuned loss balance at `x_c = 0`, the PINN only memorized one solution surface `u(x, t)` in space-time. Shifting the real starting wave breaks agreement immediately because no discrete PDE solver steps forward from the new initial state.",
      takeaway: "Classic single-instance PINNs memorize one trajectory per training run instead of generalizing across new initial conditions.",
      formalization: {
        label: "Amortization Gap",
        formula: "u_{\\text{PINN}}(x, t; \\theta_{x_c=0}) \\not\\approx \\mathcal{P}^t(u_0(\\cdot - x_c))",
        note: "Without conditioning inputs or a time-stepping solver, every new boundary condition demands retraining.",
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
          body: "Steps 1 and 2 worked on a single space-time neural field `u_θ(x, t)`. Now we switch to a **time-stepping solver loop** starting on Step 2's shifted wave (`x_c = +0.25 m`): the left plot compares `Fine N=96` (dashed black), `Coarse N=24` (orange), and the active model, while the right plot tracks **Mean Absolute Error (`MAE`)** (`avg |u_pred − u_ref|` against `Fine N=96`) across `24` **autoregressive** steps (each step's output becomes the next step's input). **`NON`** replaces the physics solver entirely; **`PRE`** trains a corrector offline on clean `K=1` pairs; **`SOL`** trains inside `K` unrolled solver steps.",
          callout: "Watch the right error curve grow step by step when a model feeds its own small errors back into step t+1.",
          presetPatch: { solMode: "non", unrollK: 1, shiftXc: 0.25 },
          canvasStage: "sol",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Starting on Step 2's shifted wave (`x_c = +0.25 m`), red **`NON`** (pure neural rollout with no physical advection solver) drops the crest behind and climbs steeply in MAE over `24` steps. Switch **Corrector Mode** to **`PRE`** (`K = 1` offline supervised correction) and compare the red curve against orange `Coarse`: keeping the coarse solver inside the forward loop helps carry the wave, yet training only on clean single steps still ignores how small errors feed into steps `t+2, t+3, ...` (**autoregressive distribution shift**).",
      tryPrompt: "Switch Corrector Mode to PRE (K=1 Offline) to compare against NON and Coarse on the 24-step rollout curve.",
      presetPatch: { solMode: "non", unrollK: 1, shiftXc: 0.25 },
      canvasStage: "sol",
      focusHandles: ["wave-shift"],
      hudIndices: [2, 3],
      visibleControls: ["solMode", "shiftXc"],
      goal: {
        prompt: "Switch Corrector Mode to PRE to inspect K=1 offline drift",
        check: (_sim, p) => String(p.solMode) === "pre",
        progressText: (_sim, p) => `Mode: ${String(p.solMode).toUpperCase()}`
      },
      whyExplanation:
        "Switching from `NON` to `PRE` immediately restores wave advection because the coarse Burgers solver carries momentum physically. Yet `PRE` still over-corrects and accumulates drift because it was never exposed to its own slightly noisy outputs during training.",
      takeaway: "Offline 1-step correctors improve on solver-free networks but still drift under multi-step feedback without unrolling.",
      formalization: {
        label: "Solver-in-the-Loop Recurrence",
        formula: "\\mathbf{s}_{t+1} = \\mathcal{P}_s\\!\\left(\\mathbf{s}_t + \\mathcal{C}_\\theta(\\mathbf{s}_t)\\right)",
        note: "The neural corrector acts directly inside the coarse time step so the solver propagates physical invariants.",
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
          body: "In Step 3, `PRE` trained only on clean ground-truth states (`K = 1`), so its own small step-1 errors grew unchecked at `t = 15`. Unrolling **`SOL`** through `K` sequential solver steps pushes exact **reverse-mode `VJP`** gradients backward through `P_s` into `C_θ`, teaching the corrector to stabilize its own rollout feedback. For implicit linear solves inside fluid simulators (such as **Conjugate Gradient (`CG`)** Poisson pressure projection), differentiable solvers avoid backpropagating through 50 internal CG iterations: because the Poisson operator is symmetric self-adjoint, the **Implicit Function Theorem** solves a single linear adjoint system directly.",
          callout: "Unrolling teaches C_θ to cancel coarse-grid truncation error, while implicit adjoints keep backward passes fast.",
          presetPatch: { solMode: "pre", unrollK: 1, shiftXc: 0.25 },
          canvasStage: "sol",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Now switch **Corrector Mode** to **`SOL (Unrolled)`** and raise **Unroll Horizon (`K`)** to `8` or higher. Exposing `C_θ` to its own multi-step feedback teaches it to cancel coarse-grid truncation error cleanly. Drag the **`Shift x_c`** handle (or slider) to test how the green `SOL` curve stays locked onto the black shifted reference wave while orange `Coarse` smears down.",
      tryPrompt: "Switch to SOL (Unrolled), set Unroll Horizon K >= 8, and drag Shift x_c to test shifted generalization.",
      presetPatch: { solMode: "pre", unrollK: 1, shiftXc: 0.25 },
      canvasStage: "sol",
      focusHandles: ["wave-shift"],
      hudIndices: [2, 3],
      visibleControls: ["solMode", "unrollK", "shiftXc"],
      goal: {
        prompt: "Enable SOL with K >= 8 and reduce final MAE below coarse solver error",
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
        "Unrolling `K >= 8` differentiable solver steps forces gradients to penalize errors that compound over time rather than only single-step mismatch. Because the learned local stencil only cancels coarse-grid truncation error, it immediately transfers to shifted waves without retraining.",
      takeaway: "K-step differentiable unrolling exposes neural correctors to their own rollout errors, curing distribution shift and generalizing to shifted waves.",
      formalization: {
        label: "Multi-Step Unrolled VJP Objective",
        formula: "\\frac{\\partial \\mathcal{L}}{\\partial \\theta} = \\sum_{t=1}^{K} \\frac{\\partial \\mathcal{L}_t}{\\partial \\mathbf{s}_t} \\left(\\prod_{j=t}^{1} \\frac{\\partial \\mathcal{P}_s}{\\partial \\tilde{\\mathbf{s}}_{j-1}}\\right) \\frac{\\partial \\mathcal{C}_\\theta}{\\partial \\theta}",
        note: "Implicit linear solves (such as Poisson pressure projection via Conjugate Gradient) reuse their self-adjoint operator via the Implicit Function Theorem instead of backpropagating internal solver iterations.",
        citations: ["um2020sol", "tompson2017"]
      },
      microCheck: {
        question: "Why does a Solver-in-the-Loop (SOL) corrector outperform an offline 1-step (PRE) corrector on long rollouts?",
        options: [
          "SOL unrolls K coupled solver steps during training, letting exact VJP gradients adapt the corrector to its own accumulated drift.",
          "SOL discards the coarse solver completely during inference so numerical diffusion vanishes.",
          "SOL freezes network weights after epoch 1 and relies on random noise injection.",
          "SOL increases the PDE residual weight α_PDE until the wave flattens smoothly to zero."
        ],
        correctIndex: 0,
        hint: "Think about what data distribution PRE sees during training versus what it encounters at rollout step t = 15.",
        explanation:
          "PRE only trains on clean reference inputs, so tiny errors at step 1 push step 2 out of distribution. SOL places the corrector inside K unrolled differentiable solver steps, exposing it to its own feedback errors and training it to stay stable."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab010-q1",
      title: "Trivial PINN Collapse",
      question: "When α_PDE is made much larger than α_BC on a homogeneous Burgers problem, why does a PINN drift toward flat u ≈ 0?",
      options: [
        "Because autodiff computes exact zero curvature at the boundary.",
        "Because u = 0 everywhere satisfies the PDE residual exactly, starving the boundary and initial-condition anchors.",
        "Because explicit CFL stability forces velocities downward to zero.",
        "Because the coarse solver adds artificial viscosity when α_PDE increases."
      ],
      correctIndex: 1,
      hint: "Ask whether the constant function u(x, t) = 0 gives zero PDE residual.",
      explanation:
        "If u = 0 everywhere, then ∂u/∂t, u ∂u/∂x, and ν ∂²u/∂x² are all zero, yielding zero PDE residual. Over-weighting α_PDE relative to α_BC lets gradient descent drop toward this trivial flat state instead of fitting the wave.",
      presetPatch: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 110, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1]
    },
    {
      id: "lab010-q2",
      title: "Autodiff vs. Discrete Stencils",
      question: "How do Variant 1 (discrete stencil) and Variant 2 (autodiff coordinate MLP) physical losses differ?",
      options: [
        "Variant 1 requires no grid at all, while Variant 2 is locked to one Cartesian spacing.",
        "Variant 1 guarantees zero residual on shifted waves, while Variant 2 cannot take second derivatives.",
        "Variant 1 evaluates finite differences on explicit grids (tied to one resolution), while Variant 2 differentiates a continuous coordinate network via autodiff.",
        "Variant 1 uses reinforcement learning rewards, while Variant 2 uses conjugate gradients."
      ],
      correctIndex: 2,
      hint: "Compare how spatial derivatives ∂u/∂x and ∂²u/∂x² are computed in a U-Net versus an MLP u_θ(x, t).",
      explanation:
        "Variant 1 applies fixed finite-difference stencils over grid outputs (fast, resolution-bound), whereas Variant 2 uses automatic differentiation on a continuous neural field u_θ(x, t) (mesh-free, slower for high-order derivatives).",
      presetPatch: { alphaBc: 1.4, alphaPde: 0.9, pinnIters: 110, shiftXc: 0, pinnVariant: "stencil" },
      canvasStage: "pinn",
      hudIndices: [0, 1]
    },
    {
      id: "lab010-q3",
      title: "Coarse Solver Smearing Cause",
      question: "In this lab's 1D Burgers simulation, why does the uncorrected coarse orange curve lose peak height faster than the fine black curve?",
      options: [
        "Real water loses mass as waves move down a channel.",
        "Coarse finite-difference discretization introduces artificial numerical diffusion.",
        "Burgers shocks violate conservation of momentum in nature.",
        "The Dirichlet wall pins at x = ±1 absorb interior kinetic energy instantly."
      ],
      correctIndex: 1,
      hint: "Both solvers run with the exact same physical viscosity ν = 0.012.",
      explanation:
        "Both grids model the identical physical viscosity ν. The extra damping on the coarse grid is a numerical truncation artifact from larger cell spacing Δx and stronger Lax-Friedrichs stabilization.",
      presetPatch: { solMode: "sol", unrollK: 1, shiftXc: 0 },
      canvasStage: "coarse-only",
      hudIndices: [2]
    },
    {
      id: "lab010-q4",
      title: "Implicit Function Theorem Adjoint",
      question: "Why do differentiable fluid solvers avoid backpropagating through every internal Conjugate Gradient (CG) iteration of a Poisson pressure solve?",
      options: [
        "Because Poisson equations are nonlinear and lack any Jacobian.",
        "Because storing CG iterates ignores boundary conditions completely.",
        "Because Poisson operators are symmetric self-adjoint, so the Implicit Function Theorem lets the backward pass solve one linear system directly.",
        "Because CG diverges whenever gradients are required."
      ],
      correctIndex: 2,
      hint: "Think about memory cost and whether the pressure inverse operator Δ⁻¹ is equal to its own transpose.",
      explanation:
        "Unrolling 50 CG iterations wastes memory and accumulates rounding drift. Using the Implicit Function Theorem, the backward pass simply reuses the linear solver once on the adjoint residual because Δ is symmetric self-adjoint.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.25 },
      canvasStage: "sol",
      hudIndices: [2, 3]
    },
    {
      id: "lab010-q5",
      title: "Why Local SOL Generalizes",
      question: "Why did shifting the starting wave to x_c = +0.35 m break the un-retrained PINN while leaving the unrolled SOL corrector accurate?",
      options: [
        "SOL trains a local translation-equivariant correction inside a physics solver that advances any new initial state.",
        "SOL automatically re-optimizes 120 Adam steps behind the scenes when x_c changes.",
        "PINNs cannot represent waves located at positive x coordinates.",
        "Coarse solvers ignore initial conditions whenever K >= 8."
      ],
      correctIndex: 0,
      hint: "Compare what function each model learns: u(x, t) directly vs. a residual correction inside P_s.",
      explanation:
        "The PINN memorized one fixed solution surface centered at x_c = 0. The SOL corrector only estimates local discretization error relative to the coarse solver, so shifting the wave simply shifts the inputs and predictions together.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.35 },
      canvasStage: "sol",
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-010-dp-vs-pinn",
      title: "DP vs. PINN Quantitative Tradeoffs",
      category: "theory",
      markdown:
        "On 1D Burgers reconstruction benchmarks in the Physics-based Deep Learning book [@thuerey2021pbdl], Differentiable Physics (DP) achieves roughly **3x lower error** (MAE `0.0638`) than a soft-residual PINN (`0.1930`) because exact discrete gradients propagate credit cleanly backward in time without conflicting BC/IC/PDE weights. The tradeoff is engineering effort: DP demands differentiable operators, custom VJPs, and memory checkpointing for long unrolls [@holl2024phiflow].",
      formula: "v^T J_{\\mathcal{P}} \\;\\equiv\\; \\text{VJP}(\\mathcal{P}, u, v)",
      citations: ["thuerey2021pbdl", "raissi2019pinn", "holl2024phiflow"]
    },
    {
      id: "dd-010-sol-scale",
      title: "Solver-in-the-Loop Across Navier-Stokes Wakes",
      category: "architecture",
      markdown:
        "Um et al. [@um2020sol] embedded a ~47k-parameter ResNet corrector directly inside a coarse fluid solver and unrolled `K` steps during training. Across 100-step wake rollouts, relative `L_2` error dropped **5x to 6x** (`0.1086 -> 0.0312`) compared to the uncorrected coarse grid, matching reference eddy shedding at a fraction of fine-grid cost.",
      citations: ["um2020sol", "tompson2017"]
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
