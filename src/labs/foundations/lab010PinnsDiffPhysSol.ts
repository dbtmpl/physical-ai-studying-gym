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
      body: "Imagine pushing a sharp crest of water down a narrow `2`-meter trough pinned still at both walls ($x = -1$ and $x = +1$). That motion follows the **1D viscous Burgers equation**, where fluid velocity $u(x, t)$ changes in time ($\\partial_t u$) because taller parts of the wave travel faster and steepen into a front ($u\\,\\partial_x u$) while physical fluid friction (**viscosity** $\\nu$) smooths sharp edges ($-\\nu\\,\\partial_{xx} u$).\n\nOn screen right now, the dashed black curve shows an accurate **fine reference simulation** split into $N = 96$ tiny spatial cells, while the solid orange curve shows a cheap **coarse solver** using only $N = 24$ wide cells. Notice how the orange peak flattens much faster than the black peak even though both use the exact same physical viscosity $\\nu$. That extra damping is a **numerical discretization artifact** called **truncation error** (artificial grid diffusion), not extra physical friction. Fine grids are accurate but slow, whereas coarse grids are fast but blurry. Over the next slides, we compare two competing ways to use neural networks to bridge that gap.",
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
      body: "Slide 1 showed why a cheap coarse grid smears a sharp Burgers wave. Our first neural strategy replaces the grid solver altogether with a **Physics-Informed Neural Network** (**PINN**). A PINN is a smooth neural network $u_\\theta(x, t)$ that takes a position $x$ and time $t$ and directly predicts velocity using weights $\\theta$. Instead of hard-coding a fluid stepper, we train it with two **soft penalty** losses: one checks the **PDE residual** $R(x, t)$ at scattered interior space-time dots (**collocation points**) weighted by $\\alpha_{\\text{PDE}}$, and the other pins the walls (**boundary conditions**, `BC`) and starting wave (**initial condition**, `IC`) weighted by $\\alpha_{\\text{BC}}$.\n\nLook at the two panels on screen right now. The left space-time heatmap colors the interior physics error $|R(x, t)|$ from dark purple (zero violation) to bright yellow (broken Burgers law), and the white horizontal dashed line picks the time slice plotted in green on the right. Watch the gradient alignment score $\\cos(g_{\\text{BC}}, g_{\\text{PDE}})$ in the panel subtitle: `+1` means both losses pull weights together, while a negative value reveals a **gradient tug-of-war** where enforcing physics fights against holding the boundary wave. Next, we test what happens when the starting wave moves.",
      callout: "A PINN balances two competing soft losses at once: boundary/initial anchors and interior Burgers PDE residuals.",
      presetPatch: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 40, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1],
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-pinn-shift",
      kicker: "Generalization Limit",
      title: "The Catch: Single-Instance PINNs Break When Waves Shift",
      body: "Slide 2 showed how soft PDE penalties can fit a single Burgers wave centered at $x_c = 0$. In real engineering, however, we rarely simulate one fixed scenario forever; we want to test new wind gusts, shifted waves, or perturbed robot motions without waiting for another training run. Here is the catch: a classic single-instance PINN bakes one specific starting wave and boundary pair straight into its weights $\\theta$, memorizing one space-time surface rather than learning a general time-stepping operator.\n\nLook at the live plot after shifting the true starting wave sideways to $x_c = +0.35\\,\\text{m}$. The new wave is **Out-of-Distribution** (**OOD**) relative to what the network memorized. On the right profile chart, the green un-retrained PINN stays stuck near $x = 0$ and splits sharply away from the dashed black reference wave, triggering the red OOD warning badge. Every new initial shape forces a standard PINN to re-optimize from scratch. Next, we see how keeping a fast differentiable solver inside the loop fixes this generalization gap.",
      callout: "Notice the red OOD badge: soft collocation fits one trajectory quickly, not a whole family of shifted flows.",
      presetPatch: { alphaBc: 1.0, alphaPde: 1.0, pinnIters: 120, shiftXc: 0.35, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-sol-loop",
      kicker: "Differentiable Physics",
      title: "Approach 2: Keeping the Coarse Solver Inside the Loop (SOL)",
      body: "Slide 3 exposed why memorizing one space-time field breaks when the starting wave shifts. **Differentiable Physics** (**DP**) takes a completely different path: it keeps the fast coarse Burgers stepper $\\mathcal{P}_s$ right inside the forward computation and passes exact **reverse-mode Vector-Jacobian Product** (**VJP**) gradients backward through time. Instead of guessing the entire wave from scratch, **Solver-in-the-Loop** (**SOL**) inserts a tiny `3`-parameter local stencil corrector $\\mathcal{C}_\\theta$ inside every coarse step, updating the state as $s_{t+1} = \\mathcal{P}_s(s_t + \\mathcal{C}_\\theta(s_t))$, and unrolls $K$ steps during training.\n\nLook at both panels on the shifted wave ($x_c = +0.35\\,\\text{m}$). On the left, green `SOL` hugs the sharp dashed black fine reference while uncorrected orange `Coarse` smears downward. On the right, the **Autoregressive Error vs. Time Step** chart tracks **Mean Absolute Error** (**MAE**) against the fine reference across `24` steps, showing green `SOL` staying far below orange `Coarse`. Because the coarse solver moves any new wave physically while $\\mathcal{C}_\\theta$ only cancels local grid blur, `SOL` generalizes effortlessly. In the next four steps, you will diagnose PINN collapse, trigger OOD failure, and cure rollout drift with unrolled `SOL`.",
      callout: "Keeping $\\mathcal{P}_s$ inside the loop lets $\\mathcal{C}_\\theta$ cancel coarse truncation error cleanly across shifted initial waves.",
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
      body: "Here we start with a classic soft-penalty failure. A completely flat velocity field $u(x, t) = 0$ everywhere satisfies the Burgers equation trivially ($0 + 0 - 0 = 0$), giving zero PDE residual! Right now, the interior physics weight $\\alpha_{\\text{PDE}}$ overwhelms the boundary weight $\\alpha_{\\text{BC}}$, creating a negative gradient alignment $\\cos(g_{\\text{BC}}, g_{\\text{PDE}})$ where the PDE term crushes the green PINN wave almost flat to zero.\n\nRebalance the two soft-loss weights so the boundary and initial wave stay firmly anchored while interior residuals still shrink, and drag the white dashed **Time t** handle vertically on the left heatmap to inspect how the wave steepens over time. You can also toggle **Autodiff** (exact continuous derivatives of $u_\\theta(x, t)$) against **FD Stencil** (finite differences on a fixed grid) to compare how each computes residuals.",
      tryPrompt: "Resolve the gradient tug-of-war between boundary anchoring and interior PDE residuals so the green PINN recovers the true wave profile accurately across time.",
      presetPatch: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 110, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      focusHandles: ["time-slice"],
      hudIndices: [0, 1],
      visibleControls: ["alphaBc", "alphaPde", "pinnIters", "pinnVariant"],
      showInspectorInGuided: true,
      goal: {
        prompt: "Escape trivial flat collapse so BC/IC error drops below `0.08` and full trajectory MAE drops below `0.12`.",
        hint: "Strengthen the BC / IC Weight while easing the PDE Weight so both losses descend together without crushing the wave to zero.",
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
          "During PINN training, you notice $\\cos(g_{\\text{BC}}, g_{\\text{PDE}}) < 0$ while the predicted Burgers wave shrinks steadily toward $u \\approx 0$. What is causing this collapse?",
        options: [
          "The coarse grid spacing $\\Delta x$ is too wide, adding Lax-Friedrichs numerical viscosity.",
          "The interior PDE loss dominates the boundary anchors and pulls weights toward the trivial zero solution $u = 0$, which has zero PDE residual.",
          "Automatic differentiation cannot evaluate second derivatives $\\partial_{xx} u$ on smooth neural networks.",
          "The wall pins at $x = \\pm 1$ inject positive energy that reverses fluid viscosity."
        ],
        correctIndex: 1,
        hint: "Plug the constant function $u(x, t) = 0$ into $\\partial_t u + u\\,\\partial_x u - \\nu\\,\\partial_{xx} u = 0$.",
        explanation:
          "Constant $u = 0$ satisfies every term of the homogeneous Burgers PDE identically. When $\\alpha_{\\text{PDE}}$ overwhelms $\\alpha_{\\text{BC}}$, gradient descent lowers the total objective fastest by flattening the wave toward zero, fighting directly against the boundary and initial-condition terms."
      },
      whyExplanation:
        "You just cured multi-objective gradient conflict inside a Physics-Informed Neural Network. Because every homogeneous PDE admits the trivial flat solution $u = 0$, an oversized residual weight pulls parameters straight toward zero and produces negative cosine alignment against the boundary loss. Giving the boundary and initial conditions sufficient authority lets both objectives cooperate, matching the steepening wave across the space-time slice.",
      takeaway: "Soft PINN penalties must balance boundary and initial anchors against interior PDE residuals to avoid collapsing toward trivial flat solutions.",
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
      body: "In Step 1, you tuned the soft loss weights until the green PINN matched the Burgers wave centered at $x_c = 0.00\\,\\text{m}$ with tiny error. That raises an important scientific question: did the PINN learn a reusable Burgers physics operator that works on new starting shapes, or did it simply memorize one fixed space-time curve?\n\nTest that hypothesis directly on the live plot. Displace the starting wave position rightward away from its trained center until the un-retrained green PINN detaches clearly from the dashed black reference wave and drives trajectory error past `0.14`. Watch the red OOD badge appear as the memorized surface fails to follow the moved physical wave, motivating why we need a real solver inside the loop in Step 3.",
      tryPrompt: "Displace the starting wave rightward out of its training center until the un-retrained single-instance PINN loses track of the true profile.",
      presetPatch: { alphaBc: 1.4, alphaPde: 0.9, pinnIters: 120, shiftXc: 0.0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      focusHandles: ["time-slice"],
      hudIndices: [0, 1],
      visibleControls: ["shiftXc", "pinnVariant"],
      goal: {
        prompt: "Shift the starting wave rightward far enough to expose the PINN amortization gap (`Trajectory MAE > 0.14`).",
        hint: "Move the Shift Wave IC slider in the positive direction until the green PINN profile stays stranded near zero while the dashed black wave moves right.",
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
        "You just exposed the **amortization gap** of classic single-instance PINNs. Even with well-balanced weights and accurate derivatives at $x_c = 0$, the network only encoded one static mapping $(x, t) \\mapsto u(x, t)$ inside its parameters $\\theta$. Because no time-stepping operator reads the new initial wave as input, shifting the real starting profile breaks agreement immediately unless you retrain from scratch.",
      takeaway: "Classic single-instance PINNs memorize one trajectory per training run instead of generalizing across shifted initial conditions.",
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
          body: "Steps 1 and 2 worked on a single space-time neural field $u_\\theta(x, t)$ that broke as soon as the wave shifted. Now we switch views to a **time-stepping solver loop** evaluated directly on Step 2's shifted wave ($x_c = +0.25\\,\\text{m}$). The left panel compares the dashed black fine reference ($N = 96$), the smeared orange coarse solver ($N = 24$), and our active neural model. The right panel plots **Mean Absolute Error** (**MAE**, the average absolute difference $|u_{\\text{pred}} - u_{\\text{ref}}|$ against the fine solver) across `24` **autoregressive** steps, meaning each step's prediction is fed back in as the next step's input.\n\nThree training architectures sit in the **Corrector Mode** selector. **NON** discards the physics solver and tries to step the wave with a pure neural network alone. **PRE** keeps the coarse physics solver in the forward loop, but trains a neural corrector offline on clean single-step (`K = 1`) pairs. **SOL** trains that exact same corrector inside $K$ coupled, unrolled solver steps. First, let us compare `NON` against `PRE` to see what bringing the coarse solver back fixes and what still goes wrong.",
          callout: "Watch the right error curve climb step by step whenever a model feeds its own tiny mistakes back into step $t+1$.",
          presetPatch: { solMode: "non", unrollK: 1, shiftXc: 0.25 },
          canvasStage: "sol",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the shifted wave right now, red **NON** (a pure neural stepper with no physical solver) falls badly behind the moving crest and climbs steeply in MAE over `24` steps because it has no built-in advection law to carry momentum cleanly. Putting the coarse physics solver back into the forward pass should help preserve wave transport immediately.\n\nSwitch the corrector into the offline single-step hybrid mode so the coarse Burgers solver advances the wave while a pre-trained neural corrector patches each step independently. Compare its red rollout error curve against both `NON` and uncorrected orange `Coarse`: notice why training only on clean ground-truth states (`K = 1`) still leaves a lingering multi-step **autoregressive distribution shift**.",
      tryPrompt: "Bring the coarse solver back into the loop with the offline single-step hybrid corrector and compare its 24-step error curve against NON and Coarse.",
      presetPatch: { solMode: "non", unrollK: 1, shiftXc: 0.25 },
      canvasStage: "sol",
      focusHandles: ["wave-shift"],
      hudIndices: [2, 3],
      visibleControls: ["solMode", "shiftXc"],
      goal: {
        prompt: "Activate the offline single-step hybrid mode to evaluate 1-step supervised correction inside a 24-step rollout.",
        hint: "Choose PRE (K=1 Offline) in Corrector Mode and watch how the red error curve behaves across the 24 autoregressive steps.",
        check: (_sim, p) => String(p.solMode) === "pre",
        progressText: (_sim, p) => `Mode: ${String(p.solMode).toUpperCase()}`
      },
      whyExplanation:
        "Bringing the coarse Burgers stepper back inside the forward loop immediately restored physical wave transport across the shifted profile, beating the solver-free network cleanly. Yet offline `PRE` training only ever sees pristine fine-grid inputs during training. The moment a tiny correction error appears at step `1`, step `2` receives a slightly perturbed input that `PRE` never saw during training, causing errors to compound over `24` steps.",
      takeaway: "Offline 1-step correctors improve on solver-free networks but still accumulate autoregressive drift without unrolled solver feedback.",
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
          body: "In Step 3, `PRE` drifted because it trained only on clean `K = 1` pairs and never felt how its own tiny step-1 errors grew by step `15`. **Solver-in-the-Loop** (**SOL**) cures that blind spot by unrolling $K$ consecutive coarse solver steps during training and sending exact **reverse-mode VJP** gradients backward through the differentiable physics operator $\\mathcal{P}_s$ into $\\mathcal{C}_\\theta$. Now the corrector feels the future cost of its own mistakes and learns to damp compounding drift.\n\nWait: what if a real 2D or 3D fluid solver runs `50` internal **Conjugate Gradient** (**CG**) iterations inside every step to enforce incompressibility (the Poisson pressure solve from Lab `0.1`)? Backpropagating through all `50` internal loop iterations would waste huge GPU memory and accumulate rounding noise. Because the Poisson operator is symmetric and self-adjoint, differentiable physics frameworks apply the **Implicit Function Theorem** to solve a single clean linear adjoint system directly on the backward pass, keeping multi-step unrolling fast and exact.",
          callout: "Multi-step unrolling teaches $\\mathcal{C}_\\theta$ to cancel coarse-grid truncation error, while implicit adjoints keep backward passes fast.",
          presetPatch: { solMode: "pre", unrollK: 1, shiftXc: 0.25 },
          canvasStage: "sol",
          hudIndices: [2, 3],
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Now put differentiable unrolling to the test on the shifted wave. Right now, offline `PRE` still drifts over the `24`-step horizon because its weights were never exposed to multi-step feedback. Switch into **unrolled Solver-in-the-Loop** training and lengthen the unroll horizon until the corrector learns to suppress compounding rollout drift and decisively beats the uncorrected coarse solver's final error.\n\nOnce the green `SOL` curve locks tightly onto the dashed black reference, drag the **Shift Wave** handle left and right across the domain. Watch green `SOL` track every shifted peak cleanly while orange `Coarse` continues to smear, showing how combining a local learned stencil with a differentiable physical stepper solves both rollout drift and shift generalization at once.",
      tryPrompt: "Enable unrolled Solver-in-the-Loop training with a multi-step horizon long enough to beat the uncorrected coarse solver, then shift the wave to test generalization.",
      presetPatch: { solMode: "pre", unrollK: 1, shiftXc: 0.25 },
      canvasStage: "sol",
      focusHandles: ["wave-shift"],
      hudIndices: [2, 3],
      visibleControls: ["solMode", "unrollK", "shiftXc"],
      goal: {
        prompt: "Use unrolled SOL over a multi-step training horizon to eliminate drift and cut final MAE below the coarse solver.",
        hint: "Select SOL (Unrolled) in Corrector Mode and extend the Unroll Horizon K well past single-step training until the green error curve stays beneath orange Coarse.",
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
        "Unrolling across a multi-step differentiable horizon sends exact VJP credit backward through $\\mathcal{P}_s$, penalizing mistakes that amplify several steps later instead of fitting only clean single-step pairs. Because the tiny `3`-parameter stencil operates locally on the coarse field, it is naturally translation-equivariant and transfers directly to shifted waves without a single step of retraining.",
      takeaway: "Multi-step differentiable unrolling exposes neural correctors to their own rollout feedback, curing drift and generalizing cleanly to shifted waves.",
      formalization: {
        label: "Multi-Step Unrolled VJP Objective",
        formula: "\\frac{\\partial \\mathcal{L}}{\\partial \\theta} = \\sum_{t=1}^{K} \\frac{\\partial \\mathcal{L}_t}{\\partial \\mathbf{s}_t} \\left(\\prod_{j=t}^{1} \\frac{\\partial \\mathcal{P}_s}{\\partial \\tilde{\\mathbf{s}}_{j-1}}\\right) \\frac{\\partial \\mathcal{C}_\\theta}{\\partial \\theta}",
        note: "Implicit linear solves (such as Poisson pressure projection via Conjugate Gradient) reuse their self-adjoint operator via the Implicit Function Theorem instead of backpropagating internal solver iterations.",
        citations: ["um2020sol", "tompson2017"]
      },
      microCheck: {
        question: "Why does a Solver-in-the-Loop (`SOL`) corrector outperform an offline 1-step (`PRE`) corrector on 24-step rollouts?",
        options: [
          "SOL unrolls $K$ coupled solver steps during training, letting exact VJP gradients adapt the corrector to its own accumulated rollout feedback.",
          "SOL removes the coarse solver completely during inference so numerical diffusion vanishes.",
          "SOL freezes network weights after step 1 and relies on random Gaussian noise injection.",
          "SOL raises the PDE residual weight $\\alpha_{\\text{PDE}}$ until the wave flattens smoothly to zero."
        ],
        correctIndex: 0,
        hint: "Compare the input distribution `PRE` sees during offline training against the slightly noisy states it encounters at rollout step $t = 15$.",
        explanation:
          "`PRE` trains only on clean ground-truth inputs, so tiny step-1 errors push step 2 out of distribution and compound over time. `SOL` places the corrector inside $K$ unrolled differentiable solver steps, exposing it to its own feedback and teaching it to stay stable."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab010-q1",
      title: "Trivial PINN Collapse",
      question: "When $\\alpha_{\\text{PDE}}$ is made much larger than $\\alpha_{\\text{BC}}$ on a homogeneous Burgers wave, why does a PINN collapse toward flat $u \\approx 0$?",
      options: [
        "Because automatic differentiation always computes zero curvature near wall boundaries.",
        "Because $u = 0$ everywhere satisfies the Burgers PDE residual identically, letting the dominant PDE term overpower the boundary and initial anchors.",
        "Because explicit CFL stability forces fluid velocities downward to zero.",
        "Because the coarse solver injects extra artificial viscosity whenever $\\alpha_{\\text{PDE}}$ rises."
      ],
      correctIndex: 1,
      hint: "Check what PDE residual value the constant function $u(x, t) = 0$ produces.",
      explanation:
        "If $u = 0$ everywhere, then $\\partial_t u$, $u\\,\\partial_x u$, and $\\nu\\,\\partial_{xx} u$ all vanish, yielding zero PDE residual. Over-weighting $\\alpha_{\\text{PDE}}$ relative to $\\alpha_{\\text{BC}}$ causes gradient descent to drop into this trivial flat basin instead of matching the starting wave.",
      presetPatch: { alphaBc: 0.1, alphaPde: 3.6, pinnIters: 110, shiftXc: 0, pinnVariant: "autodiff" },
      canvasStage: "pinn",
      hudIndices: [0, 1]
    },
    {
      id: "lab010-q2",
      title: "Autodiff vs. Discrete Stencils",
      question: "How do finite-difference stencil physics losses (Variant 1) and autodiff coordinate-MLP losses (Variant 2) differ when computing PDE residuals?",
      options: [
        "Discrete stencils require no mesh at all, while coordinate MLPs are locked to one Cartesian grid spacing.",
        "Discrete stencils guarantee zero error on shifted waves, while coordinate MLPs cannot take second derivatives.",
        "Discrete stencils evaluate finite differences on an explicit fixed grid, while coordinate MLPs differentiate a continuous field $u_\\theta(x, t)$ via automatic differentiation.",
        "Discrete stencils rely on reinforcement learning rewards, while coordinate MLPs require Conjugate Gradient solves."
      ],
      correctIndex: 2,
      hint: "Compare how spatial derivatives $\\partial_x u$ and $\\partial_{xx} u$ are computed on a grid array versus a continuous function $u_\\theta(x, t)$.",
      explanation:
        "Variant 1 computes finite-difference stencils directly over grid outputs (fast and GPU-friendly, but tied to one grid resolution), whereas Variant 2 applies automatic differentiation to a continuous coordinate MLP $u_\\theta(x, t)$ (mesh-free, but slower for higher-order derivatives).",
      presetPatch: { alphaBc: 1.4, alphaPde: 0.9, pinnIters: 110, shiftXc: 0, pinnVariant: "stencil" },
      canvasStage: "pinn",
      hudIndices: [0, 1]
    },
    {
      id: "lab010-q3",
      title: "Coarse Solver Smearing Cause",
      question: "In this lab's 1D Burgers simulation, why does the uncorrected coarse orange curve ($N = 24$) flatten much faster than the fine black curve ($N = 96$)?",
      options: [
        "Real water loses mass continuously as waves travel down a closed trough.",
        "Coarse finite-difference discretization introduces artificial numerical diffusion (truncation error) on top of the identical physical viscosity $\\nu$.",
        "Viscous Burgers waves violate conservation of momentum in physical reality.",
        "The Dirichlet zero walls at $x = \\pm 1$ instantly absorb interior kinetic energy across the whole domain."
      ],
      correctIndex: 1,
      hint: "Both solvers use the exact same physical viscosity $\\nu$, so ask what differs between `24` wide cells and `96` narrow cells.",
      explanation:
        "Both grids simulate the identical physical viscosity $\\nu$. The extra peak loss on the coarse grid is strictly a computer discretization artifact caused by wider cell spacing $\\Delta x$ and stronger numerical stabilization.",
      presetPatch: { solMode: "sol", unrollK: 1, shiftXc: 0 },
      canvasStage: "coarse-only",
      hudIndices: [2]
    },
    {
      id: "lab010-q4",
      title: "Implicit Function Theorem Adjoint",
      question: "Why do differentiable fluid solvers avoid backpropagating step-by-step through every internal Conjugate Gradient (CG) iteration of a Poisson pressure projection?",
      options: [
        "Because the linear Poisson equation has no Jacobian matrix.",
        "Because storing CG iterations ignores wall boundary conditions completely.",
        "Because CG diverges automatically whenever reverse-mode gradients are requested.",
        "Because the Poisson operator is symmetric self-adjoint, so the Implicit Function Theorem solves one direct linear adjoint system instead of unrolling 50 iterations."
      ],
      correctIndex: 3,
      hint: "Consider both GPU memory cost of saving 50 internal iterates and whether the symmetric operator $\\Delta^{-1}$ equals its own transpose.",
      explanation:
        "Unrolling `50` internal CG iterations wastes activation memory and accumulates floating-point drift. By the Implicit Function Theorem, the backward pass simply invokes the linear solver once on the adjoint residual because the discrete Laplacian is symmetric self-adjoint.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.25 },
      canvasStage: "sol",
      hudIndices: [2, 3]
    },
    {
      id: "lab010-q5",
      title: "Why Local SOL Generalizes",
      question: "Why did shifting the starting wave to $x_c = +0.35\\,\\text{m}$ break the un-retrained PINN while leaving the unrolled `SOL` corrector accurate?",
      options: [
        "SOL learns a local translation-equivariant residual correction inside a physical solver that advances any new initial state.",
        "SOL silently runs 120 fresh Adam optimization steps behind the scenes whenever $x_c$ changes.",
        "Coordinate MLPs are mathematically unable to represent waves located at positive $x$ coordinates.",
        "Coarse Burgers solvers ignore initial conditions completely once the unroll horizon exceeds 8 steps."
      ],
      correctIndex: 0,
      hint: "Contrast what each network learns: a single space-time curve $u(x, t)$ versus a local discretization fix inside $\\mathcal{P}_s$.",
      explanation:
        "The single-instance PINN memorized one solution surface anchored at $x_c = 0$. The `SOL` corrector estimates only local coarse-grid truncation error relative to $\\mathcal{P}_s$, so shifting the input wave shifts both the solver dynamics and the local correction together.",
      presetPatch: { solMode: "sol", unrollK: 8, shiftXc: 0.35 },
      canvasStage: "sol",
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-010-intro-1",
      slideId: "intro-1-wave-blur",
      title: "Modified Equation Analysis & Numerical Diffusion on Coarse Grids",
      category: "theory",
      markdown:
        "When the 1D viscous Burgers PDE $\\partial_t u + u\\partial_x u = \\nu\\partial_{xx} u$ is discretized on a coarse mesh of spacing $\\Delta x$, Taylor expansion of upwind or Lax-Friedrichs advection reveals an extra leading truncation term $\\nu_{\\mathrm{num}} \\partial_{xx} u$ with $\\nu_{\\mathrm{num}} \\propto |u|\\Delta x / 2$ [@thuerey2021pbdl]. On $N = 24$ cells, $\\nu_{\\mathrm{num}}$ rivals or exceeds physical viscosity $\\nu$, creating artificial peak smearing that vanishes as $\\Delta x \\to 0$.",
      formula: "\\partial_t u + u\\,\\partial_x u = \\big(\\nu + \\nu_{\\mathrm{num}}(\\Delta x)\\big)\\,\\partial_{xx} u + \\mathcal{O}(\\Delta x^2)",
      citations: ["thuerey2021pbdl"]
    },
    {
      id: "dd-010-intro-2",
      slideId: "intro-2-pinn-collocation",
      title: "Soft Collocation PINNs & Gradient Cosine Conflict",
      category: "theory",
      markdown:
        "Raissi et al. [@raissi2019pinn] formulated Physics-Informed Neural Networks by sampling collocation points $(x_i, t_i) \\in \\Omega$ and computing exact derivatives of $u_\\theta(x, t)$ via reverse-mode autodiff. Because the composite loss sums boundary/initial terms and higher-order PDE derivatives with sharply different eigenvalue scales, their parameter gradients $g_{\\text{BC}}$ and $g_{\\text{PDE}}$ frequently oppose one another ($\\cos(g_{\\text{BC}}, g_{\\text{PDE}}) < 0$), stalling convergence unless dynamically reweighted [@thuerey2021pbdl].",
      formula: "\\cos(g_{\\text{BC}}, g_{\\text{PDE}}) = \\frac{\\langle \\nabla_\\theta \\mathcal{L}_{\\text{BC}},\\; \\nabla_\\theta \\mathcal{L}_{\\text{PDE}} \\rangle}{\\|\\nabla_\\theta \\mathcal{L}_{\\text{BC}}\\|\\,\\|\\nabla_\\theta \\mathcal{L}_{\\text{PDE}}\\|}",
      citations: ["raissi2019pinn", "thuerey2021pbdl"]
    },
    {
      id: "dd-010-intro-3",
      slideId: "intro-3-pinn-shift",
      title: "Single-Instance Optimization vs Amortized Operator Learning",
      category: "architecture",
      markdown:
        "A vanilla PINN acts as an iterative PDE solver parameterized by neural weights rather than a general surrogate: its weights $\\theta^*$ encode one specific $(u_0, \\text{BC})$ solution surface [@thuerey2021pbdl]. Generalizing across initial conditions requires either conditioning the network on parametric inputs (operator learning) or embedding a local learned residual inside a discrete time-stepping PDE solver [@um2020sol].",
      formula: "\\theta^*(u_0) = \\arg\\min_\\theta \\mathcal{L}_{\\text{PINN}}(\\theta; u_0) \\implies u_{\\theta^*(u_0)} \\neq \\mathcal{P}^t(u_0^{\\text{new}})",
      citations: ["thuerey2021pbdl", "um2020sol"]
    },
    {
      id: "dd-010-intro-4",
      slideId: "intro-4-sol-loop",
      title: "DP vs. PINN Quantitative Tradeoffs on 1D Burgers",
      category: "theory",
      markdown:
        "On 1D Burgers reconstruction benchmarks in the Physics-based Deep Learning textbook [@thuerey2021pbdl], Differentiable Physics (DP) achieves roughly **3x lower error** (MAE `0.0638`) than a soft-residual PINN (`0.1930`) because exact discrete gradients propagate credit cleanly backward in time without conflicting BC/IC/PDE weights. The honest engineering tradeoff is implementation cost: DP requires differentiable operators, custom VJPs, and memory checkpointing for long unrolls [@holl2024phiflow].",
      formula: "v^T J_{\\mathcal{P}} \\;\\equiv\\; \\mathrm{VJP}(\\mathcal{P}, u, v)",
      citations: ["thuerey2021pbdl", "raissi2019pinn", "holl2024phiflow"]
    },
    {
      id: "dd-010-step-1",
      slideId: "step-1-pinn-balance",
      title: "Null-Space Collapse & Variant 1 vs Variant 2 Derivative Operators",
      category: "theory",
      markdown:
        "Every homogeneous PDE $\\mathcal{N}[u] = 0$ includes $u \\equiv 0$ in its null space, so an imbalanced ratio $\\alpha_{\\text{PDE}} \\gg \\alpha_{\\text{BC}}$ drives a PINN into trivial flat collapse [@raissi2019pinn; @thuerey2021pbdl]. Variant 2 computes exact continuous derivatives via autodiff on an MLP (mesh-free, higher backprop cost per second derivative), whereas Variant 1 applies discrete finite-difference stencils on grid arrays (faster, yet bounded by grid truncation error).",
      formula: "\\mathcal{N}[0] = 0 \\implies \\lim_{\\alpha_{\\text{PDE}}/\\alpha_{\\text{BC}} \\to \\infty} \\arg\\min_\\theta \\mathcal{L}_{\\text{PINN}}(\\theta) \\to u_\\theta \\equiv 0",
      citations: ["raissi2019pinn", "thuerey2021pbdl"]
    },
    {
      id: "dd-010-step-2",
      slideId: "step-2-pinn-generalization",
      title: "Translation Equivariance vs Coordinate-Space Memorization",
      category: "architecture",
      markdown:
        "Because a coordinate MLP takes absolute position $x$ directly as input, shifting the initial wave by $x_c$ moves the physical feature outside the coordinate region where the MLP learned steep gradients [@thuerey2021pbdl]. In contrast, convolutional or local-stencil correctors inside a solver operate strictly on spatial differences $u_{i+1} - u_i$, achieving exact discrete translation equivariance across arbitrary wave offsets [@um2020sol].",
      formula: "\\mathcal{C}_\\theta\\!\\left(T_{x_c} u\\right) = T_{x_c}\\, \\mathcal{C}_\\theta(u), \\qquad (T_{x_c} u)(x) = u(x - x_c)",
      citations: ["thuerey2021pbdl", "um2020sol"]
    },
    {
      id: "dd-010-bridge-3",
      slideId: "bridge-010-sol",
      title: "Autoregressive Exposure Bias in NON and PRE Rollouts",
      category: "theory",
      markdown:
        "In 1-step supervised training (`PRE`), inputs are sampled exclusively from the true fine-grid manifold $s_t^*$. During a `24`-step autoregressive rollout, the model feeds its own slightly imperfect prediction $\\hat{s}_t = s_t^* + \\epsilon_t$ into the next step, amplifying errors via the Jacobian product of $\\mathcal{P}_s \\circ (I + \\mathcal{C}_\\theta)$ [@um2020sol; @list2025unrolled]. Pure neural steppers (`NON`) suffer even worse drift because they lack the stabilizing transport physics of $\\mathcal{P}_s$.",
      formula: "\\epsilon_{t+1} \\approx \\frac{\\partial \\mathcal{P}_s}{\\partial \\tilde{s}} \\left(I + \\frac{\\partial \\mathcal{C}_\\theta}{\\partial s}\\right)\\epsilon_t + \\delta_{\\text{trunc}}",
      citations: ["um2020sol", "list2025unrolled"]
    },
    {
      id: "dd-010-step-3",
      slideId: "step-3-non-pre-drift",
      title: "Why Hybrid Solver-Plus-Corrector Beats Pure Black-Box Rollouts",
      category: "architecture",
      markdown:
        "Embedding the coarse solver $\\mathcal{P}_s$ inside the step loop forces the neural network to predict only the small residual discrepancy $\\Delta s = \\mathcal{C}_\\theta(s_t)$ rather than reconstructing nonlinear advection and boundary conditions from scratch [@um2020sol; @tompson2017]. Even before unrolling (`PRE`), this inductive bias preserves wave speed and wall pins cleanly, though unrolling is still required to prevent multi-step over-correction.",
      formula: "\\mathcal{C}_\\theta(s_t) \\approx \\mathcal{P}_s^{-1}\\!\\big(\\mathcal{R}(\\mathcal{P}_f(s_t^{\\text{fine}}))\\big) - s_t",
      citations: ["um2020sol", "tompson2017"]
    },
    {
      id: "dd-010-bridge-4",
      slideId: "bridge-010-unroll",
      title: "Implicit Function Theorem Adjoints for Poisson Pressure Solves",
      category: "systems",
      markdown:
        "In incompressible Navier-Stokes solvers, each time step solves a linear system $A p = b$ (discrete Poisson equation) using `30` to `100` Conjugate Gradient iterations [@tompson2017; @holl2024phiflow]. Rather than recording every CG iterate on the autograd tape, the Implicit Function Theorem yields the exact adjoint via a single linear solve $A^T \\lambda = \\partial \\mathcal{L}/\\partial p$, and since the discrete Laplacian satisfies $A^T = A$, the forward solver code can be reused directly.",
      formula: "A p = b \\implies \\frac{\\partial \\mathcal{L}}{\\partial b} = A^{-T}\\frac{\\partial \\mathcal{L}}{\\partial p} = A^{-1}\\frac{\\partial \\mathcal{L}}{\\partial p}",
      citations: ["tompson2017", "holl2024phiflow"]
    },
    {
      id: "dd-010-step-4",
      slideId: "step-4-sol-unroll",
      title: "Solver-in-the-Loop Across Navier-Stokes Wakes & Transient Flows",
      category: "architecture",
      markdown:
        "Um et al. [@um2020sol] embedded a `~47k`-parameter ResNet corrector directly inside a coarse fluid solver and unrolled $K$ steps during training. Across `100`-step wake rollouts, relative $L_2$ error dropped **5x to 6x** (`0.1086` down to `0.0312`) compared to the uncorrected coarse grid, matching reference vortex shedding at a fraction of fine-grid cost. Recent analyses [@list2025unrolled] confirm that exact differentiable solver gradients through the unroll significantly outperform detached rollouts on transient dynamics.",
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
