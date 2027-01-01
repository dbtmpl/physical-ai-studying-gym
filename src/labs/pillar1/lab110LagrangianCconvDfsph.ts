import React from "react";
import {
  PALETTE,
  clamp,
  computeResponsiveTwoPanels,
  divergingColor,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type CconvForceResult,
  type SphTankState,
  buildDefaultCconvKernel,
  cconvCubicWindow,
  computeCconvForces,
  initSphTank,
  mapBallToCube2D,
  stepSphTank
} from "../../sim/pbdlCfdGen";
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

export interface Lab110Sim {
  tank: SphTankState;
  probeX: number;
  probeY: number;
  cconvRes: CconvForceResult;
  kernel: number[][];
}

function toSafeRect(box: { x: number; y: number; w: number; h: number }, root: SafeRect): SafeRect {
  return { x: box.x, y: box.y, w: box.w, h: box.h, cx: box.x + box.w * 0.5, cy: box.y + box.h * 0.5, fullW: root.fullW, fullH: root.fullH };
}

function refreshCconv(sim: Lab110Sim, params: LabParams): CconvForceResult {
  const radius = clamp(Number(params.radius ?? 0.22), 0.1, 0.34);
  const mode = String(params.convMode ?? "unconstrained") === "antisymmetric" ? "antisymmetric" : "unconstrained";
  sim.cconvRes = computeCconvForces(sim.tank.particles, radius, sim.kernel, mode);
  return sim.cconvRes;
}

const Lab110Inspector: React.FC<LabInspectorProps<Lab110Sim>> = ({ sim, params }) => {
  const res = refreshCconv(sim, params);
  return React.createElement(
    "div",
    { style: { display: "grid", gap: "8px", fontSize: "12px", color: PALETTE.ink } },
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "SPH Tank Diagnostics"),
      React.createElement("div", null, `Density Error |Δρ/ρ₀|: ${(sim.tank.densityErr * 100).toFixed(2)}%`),
      React.createElement("div", null, `Velocity Div Proxy: ${sim.tank.divErr.toFixed(3)}`),
      React.createElement("div", null, `Avg Neighbors in R: ${res.avgNeighbors.toFixed(1)}`)
    ),
    React.createElement(
      "div",
      { style: { padding: "8px 10px", background: "#f8fafc", border: `1px solid ${PALETTE.line}`, borderRadius: "8px" } },
      React.createElement("div", { style: { fontWeight: 700, marginBottom: "4px" } }, "Newton's 3rd Law Audit"),
      React.createElement("div", null, `Σ F_x: ${res.netFx.toExponential(2)}`),
      React.createElement("div", null, `Σ F_y: ${res.netFy.toExponential(2)}`),
      React.createElement("div", null, `||Σ F||: ${res.netMomentumErr.toExponential(2)}`)
    )
  );
};

function tankInnerRect(box: { x: number; y: number; w: number; h: number }) {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  return {
    x: box.x + pad,
    y: box.y + headerH,
    w: Math.max(20, box.w - pad * 2),
    h: Math.max(20, box.h - headerH - pad)
  };
}

function tankSquareGeom(box: { x: number; y: number; w: number; h: number }, showRadius: boolean) {
  const inner = tankInnerRect(box);
  const topReserve = showRadius && inner.h >= 140 ? 16 : 2;
  const botReserve = showRadius ? 20 : 4;
  const availH = Math.max(70, inner.h - topReserve - botReserve);
  const side = Math.max(76, Math.min(inner.w - 16, availH));
  const x0 = inner.x + (inner.w - side) * 0.5;
  const y0 = inner.y + topReserve + (availH - side) * 0.5;
  return { inner, side, x0, y0 };
}

function drawTankPanel(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  sim: Lab110Sim,
  params: LabParams,
  showRadius: boolean
) {
  const solver = String(params.solver ?? "dfsph");
  const mode = String(params.convMode ?? "unconstrained");
  const radius = clamp(Number(params.radius ?? 0.22), 0.1, 0.34);
  const solverLabel = solver === "dfsph" ? "DFSPH" : "Soft EOS";
  const modeLabel = mode === "antisymmetric" ? "Antisymmetric" : "Unconstrained";
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    "2D Lagrangian Particle Tank",
    showRadius ? `${solverLabel} · ${modeLabel}` : solverLabel,
    PALETTE.blue
  );
  const { side, x0, y0 } = tankSquareGeom(box, showRadius);
  const toX = (x: number) => x0 + x * side;
  const toY = (y: number) => y0 + (1 - y) * side;

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(x0 + 0.04 * side, y0 + 0.14 * side, 0.92 * side, 0.82 * side);

  // Boundary wall particles
  for (const b of sim.tank.boundary) {
    ctx.fillStyle = "#475569";
    ctx.beginPath();
    ctx.arc(toX(b.x), toY(b.y), 3.8, 0, Math.PI * 2);
    ctx.fill();
  }

  // Ball-query neighborhood circle around probe particle
  if (showRadius) {
    const px = toX(sim.probeX);
    const py = toY(sim.probeY);
    ctx.save();
    ctx.fillStyle = "rgba(42,120,214,0.09)";
    ctx.strokeStyle = PALETTE.blue;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.arc(px, py, radius * side, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Fluid particles colored by local density compression relative to calibrated rest density
  const restRho = 1.0 + 8.6 * Math.pow(radius / 0.22, 2);
  for (const p of sim.tank.particles) {
    const dRatio = (p.rho - restRho) / Math.max(1.5, restRho * 0.35);
    const isInBall = showRadius && Math.hypot(p.x - sim.probeX, p.y - sim.probeY) < radius;
    ctx.fillStyle = isInBall ? PALETTE.orange : divergingColor(clamp(dRatio, -1, 1), 0.92);
    ctx.beginPath();
    ctx.arc(toX(p.x), toY(p.y), 5.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "rgba(15,23,42,0.35)";
    ctx.lineWidth = 0.8;
    ctx.stroke();
  }

  // Net phantom momentum drift arrow & cleanly separated bottom pill below tank bounds
  if (showRadius) {
    const res = sim.cconvRes;
    if (res.netMomentumErr > 1e-6) {
      const ax = clamp(res.netFx * 42, -52, 52);
      const ay = clamp(-res.netFy * 42, -52, 52);
      drawArrow(ctx, x0 + side * 0.5, y0 + side * 0.28, x0 + side * 0.5 + ax, y0 + side * 0.28 + ay, {
        color: PALETTE.red,
        lineWidth: 2.5
      });
      drawPillLabel(ctx, `Drift ||ΣF||=${res.netMomentumErr.toFixed(2)}`, inner.cx, y0 + side + 10, {
        color: PALETTE.red,
        border: `${PALETTE.red}55`,
        font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
        bounds: inner
      });
    } else {
      drawPillLabel(ctx, "ΣF = 0 (Conserved!)", inner.cx, y0 + side + 10, {
        color: PALETTE.green,
        border: `${PALETTE.green}55`,
        font: "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace",
        bounds: inner
      });
    }
  }
}

function drawCconvKernelPanel(
  ctx: CanvasRenderingContext2D,
  box: SafeRect,
  sim: Lab110Sim,
  params: LabParams
) {
  const mode = String(params.convMode ?? "unconstrained");
  const radius = clamp(Number(params.radius ?? 0.22), 0.1, 0.34);
  const inner = drawPanelFrame(
    ctx,
    box.x,
    box.y,
    box.w,
    box.h,
    "4×4 Continuous Conv Kernel g(Λ(Δx))",
    mode === "antisymmetric" ? "G(−d) = −G(d)" : "Unconstrained",
    mode === "antisymmetric" ? PALETTE.green : PALETTE.purple
  );
  const eff = sim.kernel.map((row, r) =>
    row.map((val, c) => (mode === "antisymmetric" ? 0.5 * (val - sim.kernel[3 - r][3 - c]) : val))
  );
  const sideBySide = inner.h < 155 && inner.w >= 210;
  const kSide = sideBySide
    ? Math.max(58, Math.min(inner.w * 0.44, inner.h - 14))
    : Math.max(68, Math.min(inner.w - 32, inner.h - 82));
  const kx = sideBySide ? inner.x + 8 : inner.x + (inner.w - kSide) * 0.5;
  const ky = sideBySide ? inner.y + (inner.h - kSide) * 0.5 : inner.y + 8;
  const cell = kSide / 4;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const v = eff[r][c];
      ctx.fillStyle = divergingColor(clamp(v / 0.45, -1, 1), 0.9);
      ctx.fillRect(kx + c * cell, ky + r * cell, cell - 1, cell - 1);
      ctx.fillStyle = Math.abs(v) > 0.2 ? "#fff" : PALETTE.ink;
      ctx.font = kSide < 84
        ? "600 7.5px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(v.toFixed(2), kx + c * cell + cell * 0.5, ky + r * cell + cell * 0.5);
    }
  }
  ctx.strokeStyle = PALETTE.slate;
  ctx.strokeRect(kx, ky, kSide, kSide);

  // Project live neighbors around probe particle through odd ball-to-cube map Λ
  for (const p of sim.tank.particles) {
    const dx = p.x - sim.probeX;
    const dy = p.y - sim.probeY;
    const dist = Math.hypot(dx, dy);
    if (dist > 1e-6 && dist < radius) {
      const [u, v] = mapBallToCube2D(dx, dy, radius);
      const px = kx + (u + 1) * 0.5 * kSide;
      const py = ky + (1 - (v + 1) * 0.5) * kSide;
      ctx.fillStyle = PALETTE.ink;
      ctx.beginPath();
      ctx.arc(px, py, kSide < 84 ? 2.4 : 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  // Cubic radial window graph a(r) = (1 - r²/R²)³
  const gx = sideBySide ? kx + kSide + 14 : inner.x + 22;
  const gw = sideBySide ? Math.max(50, inner.x + inner.w - gx - 6) : Math.max(80, inner.w - 40);
  const gh = sideBySide
    ? Math.max(28, kSide - 18)
    : Math.max(28, Math.min(54, inner.h - kSide - 34));
  const gy = sideBySide ? ky + 4 : ky + kSide + 12;
  if (gh >= 24 && gw >= 40) {
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(gx, gy, gw, gh);
    ctx.strokeStyle = PALETTE.blue;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 32; i++) {
      const frac = i / 32;
      const a = cconvCubicWindow(frac * radius, radius);
      const px = gx + frac * gw;
      const py = gy + gh - a * (gh - 6) - 2;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.fillStyle = PALETTE.sub;
    ctx.font = sideBySide
      ? "600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace"
      : "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(
      sideBySide ? `a(r)=(1−r²/R²)³ R=${radius.toFixed(2)}` : `a(r) = (1 − r²/R²)³   (R = ${radius.toFixed(2)})`,
      gx + gw * 0.5,
      gy + gh + 12
    );
  }
}

export const lab110LagrangianCconvDfsph: LabDefinition<Lab110Sim> = {
  slug: "lagrangian-particles-cconv-dfsph",
  code: "1.10",
  pillarId: "pillar1",
  title: "Lagrangian Fluids, DFSPH & Continuous Convolutions",
  shortTitle: "SPH & CConv Fluids",
  subtitle:
    "Explore meshless fluid particles, Divergence-Free SPH pressure projection, ball-to-cube Continuous Convolutions (CConv), and antisymmetric momentum conservation.",
  tags: ["Physics Theory", "ML Architecture", "Foundational"],
  previewKind: "cconv",
  controlsSummary:
    "Drag the ball-query probe across the particle tank, switch compressible EOS vs. DFSPH, and toggle unconstrained vs. antisymmetric CConv.",
  landmarkPapers: ["thuerey2021pbdl", "bender2015dfsph", "ummenhofer2020cconv", "prantl2022momentum"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: SPH & CConv Fluids",
      body: "Pouring honey into a bowl or dropping a column of water inside a glass tank sends thin sheets and droplets flying in every direction. In this lab, you will explore how particle-based solvers simulate splashing liquids without a fixed mesh, why reactive springs make water bounce like gelatin, and how neural particle convolutions obey Newton's third law.",
      callout: "Explore meshless fluid particles, Divergence-Free SPH pressure projection, ball-to-cube Continuous Convolutions (CConv), and antisymmetric momentum conservation.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-particles",
      kicker: "Meshless Fluids",
      title: "Why Splashing Liquids Break Fixed Eulerian Grids",
      body: "Earlier CFD labs used an **Eulerian** grid of stationary cells watching fluid pass by, which blurs thin droplets and wastes memory tracking empty air. **Lagrangian particle methods** flip that viewpoint by riding along with the liquid itself. Each dot carries fixed mass $m_j$ and velocity $\\mathbf{v}_j$, and estimates local **density** by summing nearby neighbor masses through a smooth weight kernel $W$ of cutoff radius $R$: $\\rho_i = \\sum_j m_j W(\\|\\mathbf{x}_i - \\mathbf{x}_j\\|, R)$.\n\nOn screen right now is a 2D **dam break** collapsing under gravity. Colors track compression relative to target **rest density** $\\rho_0$ (blue marks loose droplets, red marks squeezed fluid), while stationary dark gray wall particles prevent density gaps along the tank floor and walls. Next, we see why naive spring-like forces make water bounce like gelatin.",
      callout: "Colors track local compression relative to rest density ρ₀: blue shows loose droplets while red shows squeezed packets.",
      presetPatch: { solver: "compressible", convMode: "unconstrained", radius: 0.22, gravity: 1.4, restState: false },
      canvasStage: "tank",
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-2-dfsph",
      kicker: "Incompressible Particles",
      title: "Soft EOS Springs vs. DFSPH Dual Projection",
      body: "Slide 1 showed how Lagrangian particles track wild splashes naturally without a fixed mesh. Real liquid water is nearly **incompressible**, meaning its density stays constant as it moves ($D\\rho/Dt = -\\rho\\,\\nabla \\cdot \\mathbf{v} = 0$).\n\nThe simplest naive fix is a reactive **Equation of State (EOS)** solver: wait until particles crowd together, then push them apart with a stiff spring $p(\\rho)$. That reactive delay makes the collapsing column squish and bob like soft gelatin, a pure **solver compressibility artifact** rather than real water physics.\n\n**Divergence-Free Smoothed Particle Hydrodynamics (DFSPH)** replaces those mushy springs with two fast iterative projections at every tick. The first projection nudges positions so $\\rho_i$ stays pinned near $\\rho_0$ (shrinking **Density Err** in the HUD). The second removes inward relative velocities so the **Div Proxy** ($\\nabla \\cdot \\mathbf{v} \\approx 0$) stays near zero. Next, we ask how a neural network can learn fluid forces straight from scattered particles.",
      callout: "Switching from Soft EOS to DFSPH cuts both Density Err and Div Proxy sharply, stopping gelatinous bounce artifacts.",
      presetPatch: { solver: "dfsph", convMode: "antisymmetric", radius: 0.22, gravity: 1.4, restState: false },
      canvasStage: "tank",
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-cconv",
      kicker: "Point-Cloud Convolutions",
      title: "Continuous Convolutions: Support Ball and Smooth Window",
      body: "Slide 2 showed how physics-based DFSPH enforces incompressible splashes on moving particles. Now suppose we want a neural network to learn fluid dynamics straight from particle clouds. Standard **Convolutional Neural Networks (CNNs)** fail immediately because they expect neat pixel neighbors (`left`, `right`, `up`, `down`), which do not exist inside swirling water droplets.\n\n**Continuous Convolutions (CConv)** generalize filters to scattered particles. Around any probe particle, `CConv` draws a dashed **support ball** of **search radius** $R$ and gathers the $k$ nearby orange neighbors inside it in $O(N \\cdot k)$ time.\n\nEach neighbor is weighted by the smooth cubic window $a(r) = (1 - r^2 / R^2)^3$, plotted at the bottom right. Quick gut check: at the probe center ($r = 0$), $a(0) = 1$; right at the ball's rim ($r = R$), both $a(R) = 0$ and its slope flatten to zero, so particles glide in and out of the neighborhood smoothly with zero pop-in jerk. Next, we see how `CConv` evaluates learnable filter weights at arbitrary offsets.",
      callout: "The cubic window a(r) fades smoothly to zero at radius R so entering or leaving particles never trigger abrupt force jumps.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-odd-map",
      kicker: "Ball-to-Cube Kernel",
      title: "Odd Ball-to-Cube Map and Trainable 4x4 Kernel",
      body: "Slide 3 gathered orange neighbor particles inside a circular ball of radius $R$ and weighted them smoothly by distance. How do you evaluate a fast learnable filter at arbitrary continuous offsets $\\mathbf{d}_{ij} = \\mathbf{x}_j - \\mathbf{x}_i$ without running a slow neural network on every particle pair?\n\n`CConv` stores trainable weights $g$ on a tiny **`4x4` grid** (`4x4x4` in 3D), shown on the right panel (blue = negative, red/orange = positive). A smooth **ball-to-cube map** $\\Lambda$ warps the circular support ball onto that square grid, and it is strictly **odd** ($\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$), meaning opposite offsets land in exact opposite cells.\n\nCombining the window sum $a_N(i) = \\sum_j a(r_{ij})$ with bilinear weight lookup gives $(f * g)(\\mathbf{x}_i) = \\frac{1}{a_N(i)} \\sum_j a(r_{ij}) f(\\mathbf{x}_j) g(\\Lambda(\\mathbf{d}_{ij}))$. Black dots on the right show where each orange neighbor lands inside the `4x4` grid. Next, we expose a hidden physics violation inside unconstrained `CConv`.",
      callout: "Black dots mark where orange neighbors inside the circular support ball land on the square 4x4 trainable kernel via the odd map Λ.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.28, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-momentum",
      kicker: "Newton's Third Law",
      title: "Pair Normalization and Antisymmetric Kernels",
      body: "Imagine floating a quiet puddle of water in zero gravity with no external push. By **Newton's third law**, every push that particle $i$ exerts on neighbor $j$ must be met by an equal and opposite push ($F_{ij} = -F_{ji}$). Adding up every internal force therefore gives $\\sum F = 0$: an isolated puddle can never accelerate itself sideways out of thin air.\n\nLook at the red arrow and `Drift` readout on screen. An unconstrained `CConv` kernel breaks that law in two ways, creating a pure **neural-architecture artifact**. First, its learned `4x4` weights do not enforce opposite-cell symmetry ($G(-\\mathbf{d}) \\neq -G(\\mathbf{d})$). Second, dividing each particle's output by its own local crowding sum $a_N(i) = \\sum_j a(r_{ij})$ ruins cancellation whenever one particle sits at the edge and its neighbor sits in the dense interior ($a_N(i) \\neq a_N(j)$).\n\n**Antisymmetric CConv** locks opposite kernel cells to exact negatives ($G[3-r][3-c] = -G[r][c]$) and pairs odd $\\Lambda$ with symmetric pair scaling so $\\sum F = 0$ identically. Now you take the controls to test every piece hands-on.",
      callout: "Even an antisymmetric filter leaks momentum if particle-specific normalization a_N(i) differs from a_N(j) across a pair.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: true },
      canvasStage: "cconv",
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    solver: "compressible",
    convMode: "unconstrained",
    radius: 0.22,
    gravity: 1.4,
    restState: false
  },
  controls: [
    {
      kind: "segment",
      key: "solver",
      label: "Particle Pressure Solver",
      options: [
        { value: "compressible", label: "Soft EOS" },
        { value: "dfsph", label: "DFSPH" }
      ]
    },
    {
      kind: "segment",
      key: "convMode",
      label: "CConv Kernel Symmetry",
      options: [
        { value: "unconstrained", label: "Unconstrained" },
        { value: "antisymmetric", label: "Antisymmetric" }
      ]
    },
    { kind: "slider", key: "radius", label: "Search Radius (R)", min: 0.1, max: 0.34, step: 0.02, format: (v) => v.toFixed(2) },
    { kind: "slider", key: "gravity", label: "Gravity", min: 0.0, max: 2.5, step: 0.1, format: (v) => v.toFixed(1) },
    { kind: "toggle", key: "restState", label: "Zero-G Resting Audit", onLabel: "Resting", offLabel: "Dam Break" }
  ],
  presets: [
    {
      id: "dam-break-eos",
      label: "Soft EOS Dam Break",
      description: "Weak spring repulsion allows noticeable compression bobbing.",
      params: { solver: "compressible", convMode: "unconstrained", radius: 0.22, gravity: 1.4, restState: false }
    },
    {
      id: "dfsph-incomp",
      label: "DFSPH + Antisymmetric",
      description: "Constant-density projection paired with exact Newton 3rd-law pair conservation.",
      params: { solver: "dfsph", convMode: "antisymmetric", radius: 0.22, gravity: 1.4, restState: false }
    },
    {
      id: "phantom-drift-audit",
      label: "Zero-G Phantom Drift",
      description: "Unconstrained CConv pushes an isolated resting cluster sideways with ΣF ≠ 0.",
      params: { solver: "dfsph", convMode: "unconstrained", radius: 0.26, gravity: 0.0, restState: true }
    }
  ],
  steps: [
    {
      id: "step-1-dfsph",
      title: "Eliminate Compressible Clumping With Dual Projection",
      body: "On screen, the dam-break column slams into the right tank wall under the starting **Soft EOS** solver at `Gravity = 1.4`, squishing into bright red compression clumps with elevated **Density Err** and **Div Proxy** readouts in the HUD.\n\nA graphics programmer inspects the bouncing wave and claims the red compression spikes are caused solely by strong gravity rather than the pressure solver itself. Put that claim to the test without turning off gravity: find a pressure-enforcement regime that eliminates the gelatinous compressibility artifact and pulls both HUD errors tightly down.",
      tryPrompt: "Falsify the gravity-only claim by eliminating the springy compressibility artifact in the collapsing dam-break wave without disabling gravity.",
      presetPatch: { solver: "compressible", convMode: "unconstrained", radius: 0.22, gravity: 1.4, restState: false },
      canvasStage: "tank",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      visibleControls: ["solver", "gravity"],
      goal: {
        prompt: "Eliminate the compressible spring-clumping artifact in the collapsing wave while keeping gravity active.",
        hint: "If Soft EOS reacts with pressure springs only *after* density $\\rho$ already exceeds $\\rho_0$, which solver directly projects out both density drift and inward velocity divergence at every step?",
        check: (_sim, p) => String(p.solver) === "dfsph",
        progressText: (_sim, p) => `Solver: ${String(p.solver).toUpperCase()}`
      },
      whyExplanation:
        "You just refuted the gravity-only claim by replacing reactive equation-of-state springs ($p(\\rho) \\propto (\\rho/\\rho_0)^7 - 1$) with explicit dual-constraint projection. At every step, DFSPH iteratively projects out both particle overlap ($\\rho_i = \\rho_0$) and approaching relative velocity ($\\nabla \\cdot \\mathbf{v} = 0$), suppressing mushy compression waves; the engineering tradeoff is extra per-step neighbor passes in exchange for much larger explicit time steps than stiff Tait EOS.",
      takeaway: "DFSPH prevents compressible clumping in particle fluids by projecting out both density error and velocity divergence at each step.",
      formalization: {
        label: "SPH Density Estimate",
        formula: "\\rho_i = \\sum_{j} m_j\\, W(\\|x_i - x_j\\|, R) + \\sum_{b \\in \\text{wall}} m_b\\, W(\\|x_i - x_b\\|, R)",
        note: "Here $W(\\|x_i - x_j\\|, R)$ is the smoothing kernel, $m_j$ is fluid particle mass, and $m_b$ is stationary wall particle mass preventing density deficits near walls.",
        citations: ["bender2015dfsph"]
      }
    },
    {
      id: "step-2-ball-query",
      title: "Explore the Neighborhood Ball and Continuous Kernel",
      bridgePages: [
        {
          id: "bridge-110-cconv",
          kicker: "Concept Bridge",
          title: "From Physics Particles to Continuous Convolutions",
          body: "Step 1 stabilized real SPH fluid motion inside the tank. Now look at the newly opened right-hand panel: instead of hand-coded physics rules, a **Continuous Convolution (CConv)** learns fluid force updates directly from scattered particle clouds in $O(N \\cdot k)$ time for $k$ neighbors.\n\nEvery orange fluid particle inside the dashed probe circle on the left passes through the odd ball-to-cube map $\\Lambda$ and lands as a **black dot** inside the **`4x4` trainable kernel grid** on the right (blue = negative weights, red/orange = positive), weighted by the smooth cubic window $a(r) = (1 - r^2/R^2)^3$. Next, you will test how neighborhood support size governs sample coverage across the `4x4` filter.",
          callout: "Notice how a(r) drops gently to zero at radius R so particles enter and exit the filter smoothly without popping.",
          presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 1.0, restState: false },
          canvasStage: "cconv",
          hudIndices: [2, 3]
        }
      ],
      body: "Right now, the dashed search ball around **Probe R** starts tight at $R = 0.14$, capturing only a sparse handful of orange neighbors and leaving most cells of the `4x4` continuous kernel grid empty.\n\nAn engineer keeps $R = 0.14$ to maximize GPU throughput and claims that just two or three nearest droplets already give the `4x4` continuous filter smooth directional coverage across splashing waves. Drag **Probe R** across dense regions and splashing edges to test that claim, then find a neighborhood support regime that populates multiple rings of neighbors across the `4x4` filter.",
      tryPrompt: "Test the minimal-cutoff claim by dragging **Probe R** across splashing edges and reaching a neighborhood support regime that populates multiple rings of droplets across the `4x4` filter.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.14, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      focusHandles: ["ball-probe"],
      autoPlay: true,
      visibleControls: ["radius"],
      goal: {
        prompt: "Reach a dense local neighborhood regime where the `4x4` continuous kernel integrates across multiple rings of fluid particles.",
        hint: "In 2D, average neighbor count scales roughly as $k \\propto \\rho_0 \\pi R^2$; how must cutoff radius $R$ respond so black neighbor dots span multiple rings inside the `4x4` grid?",
        check: (_sim, p) => Number(p.radius) >= 0.26,
        progressText: (_sim, p) => `R = ${Number(p.radius).toFixed(2)}`
      },
      whyExplanation:
        "You just demonstrated the coverage-versus-compute tradeoff of continuous particle convolutions. Enlarging support radius $R$ raises neighbor count as $k \\propto R^2$ in 2D ($R^3$ in 3D), bridging sparse splash gaps so bilinear lookup over the `4x4` filter sees smooth multi-ring velocity gradients; the systems tradeoff is that doubling $R$ multiplies 3D neighbor interactions by `8x`, so production `CConv` networks stack several moderate-radius layers instead of using one giant support ball.",
      takeaway: "Continuous Convolutions weight neighbors with smooth cubic falloff and warp the support ball onto a compact trainable `4x4` grid at $O(N R^d)$ cost.",
      formalization: {
        label: "Normalized Continuous Convolution",
        formula: "(f * g)(x) = \\frac{1}{a_{\\mathcal{N}}} \\sum_{i \\in \\mathcal{N}(x, R)} a(x_i, x)\\, f(x_i)\\, g(\\Lambda(x_i - x))",
        note: "The cubic window $a(x_i, x) = (1 - \\|\\Delta x\\|^2/R^2)^3$ vanishes smoothly along with its first two derivatives at $r = R$.",
        citations: ["ummenhofer2020cconv"]
      }
    },
    {
      id: "step-3-phantom-drift",
      title: "Expose Artificial Phantom Drift in Zero-G",
      bridgePages: [
        {
          id: "bridge-110-momentum-audit",
          kicker: "Concept Bridge",
          title: "The Zero-G Resting Puddle Test and Pair Normalization",
          body: "Step 2 showed how `CConv` maps particle neighborhoods into fast learnable filters. Now we put that neural architecture through a strict conservation audit: in an isolated system with zero gravity and zero wall contact, **Newton's third law** ($F_{ij} = -F_{ji}$) guarantees exact zero net internal force ($\\sum F = \\mathbf{0}$).\n\nUnconstrained `CConv` can violate that law through both asymmetric filter weights ($G(-\\mathbf{d}) \\neq -G(\\mathbf{d})$) and asymmetric particle-specific normalization ($a_N(i) \\neq a_N(j)$). Next, you will isolate a motionless liquid in zero gravity to test whether unconstrained learned filters obey Newton's third law.",
          callout: "An isolated zero-gravity resting puddle has zero external forces, exposing any nonzero net internal force immediately.",
          presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: false },
          canvasStage: "cconv",
          hudIndices: [2, 3]
        }
      ],
      body: "Gravity is already set to zero, yet the dam-break wave is still colliding with tank walls while the **Unconstrained** kernel is active. A researcher inspects this sloshing clip and argues that because fluid hits container walls anyway, you cannot prove an unconstrained `CConv` network breaks linear momentum conservation.\n\nDesign a clean physical audit with zero external wall collisions under the unconstrained kernel to test whether internal neural forces truly sum to zero or invent a nonzero phantom push out of thin air.",
      tryPrompt: "Isolate the fluid from external wall impacts under the unconstrained kernel to falsify exact linear momentum conservation ($\\|\\sum F\\| = 0$).",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: false },
      canvasStage: "cconv",
      autoPlay: true,
      visibleControls: ["restState", "convMode"],
      goal: {
        prompt: "Run an isolated zero-external-force resting audit under the unconstrained kernel to expose nonzero phantom net momentum drift.",
        hint: "To prove a nonzero net force $\\sum F \\neq \\mathbf{0}$ comes purely from internal neural weights rather than tank wall collisions, which initial fluid configuration should you audit while keeping the unconstrained kernel active?",
        check: (sim, p) => {
          const r = refreshCconv(sim, p);
          return Boolean(p.restState) && String(p.convMode) === "unconstrained" && r.netMomentumErr > 0.01;
        },
        progressText: (sim, p) => {
          const r = refreshCconv(sim, p);
          return `||ΣF|| = ${r.netMomentumErr.toExponential(1)}`;
        }
      },
      whyExplanation:
        "You just caught a learned fluid surrogate violating Newton's third law in broad daylight. Inside an isolated zero-gravity puddle with zero wall contact, an unconstrained kernel evaluates unmatched weights on opposite offsets ($G(\\mathbf{d}) + G(-\\mathbf{d}) \\neq 0$) and weights pairs asymmetrically, injecting a persistent net impulse ($\\|\\sum F\\| > 0$) that makes a resting fluid drift sideways across long rollouts.",
      takeaway: "Unconstrained learned particle kernels leak linear momentum even inside an isolated zero-gravity resting puddle.",
      formalization: {
        label: "Newton's Third Law Condition",
        formula: "F_{ij} = -F_{ji} \\;\\Longrightarrow\\; \\sum_{i} \\sum_{j \\neq i} F_{ij} = \\mathbf{0}",
        note: "Any mismatch in either opposite kernel sign or pairwise normalization breaks exact force cancellation.",
        citations: ["prantl2022momentum"]
      }
    },
    {
      id: "step-4-antisymmetric-fix",
      title: "Restore Exact Momentum Conservation",
      body: "On screen, the isolated zero-gravity resting puddle sits under the **Unconstrained** kernel with a red phantom net-force arrow and nonzero `||ΣF|| Drift` in the HUD.\n\nA colleague suggests that this phantom drift is merely a neighborhood-cutoff discretization artifact that can be eliminated down to floating-point zero simply by tuning search radius $R$, without constraining the `4x4` kernel weights. Test that hypothesis on the resting puddle, then find the kernel configuration that drives net momentum drift to exact floating-point zero (`< 1e-12`) and complete the concept check.",
      tryPrompt: "Test whether radius tuning alone stops phantom drift, then find the configuration that drives net momentum error $\\|\\sum F\\|$ to floating-point zero on the resting puddle and answer the check.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: true },
      canvasStage: "cconv",
      autoPlay: true,
      visibleControls: ["convMode", "radius"],
      goal: {
        prompt: "Eliminate phantom momentum drift on the isolated resting puddle down to floating-point precision.",
        hint: "If changing search radius $R$ still leaves opposite entries $G(u, v)$ and $G(-u, -v)$ unequal, what algebraic symmetry across opposite `4x4` kernel cells forces every pair sum $F_{ij} + F_{ji}$ to cancel identically?",
        check: (sim, p) => {
          const r = refreshCconv(sim, p);
          return String(p.convMode) === "antisymmetric" && r.netMomentumErr < 1e-12;
        },
        progressText: (sim, p) => {
          const r = refreshCconv(sim, p);
          return `||ΣF|| = ${r.netMomentumErr.toExponential(1)}`;
        }
      },
      whyExplanation:
        "You just proved that structural symmetry beats heuristic tuning. Radius changes merely re-weight an asymmetric filter, leaving nonzero net force. Projecting weights onto $G_{\\text{anti}}(u,v) = \\frac{1}{2}(G(u,v) - G(-u,-v))$ together with an odd warp $\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$, symmetric window $a(r_{ij}) = a(r_{ji})$, and symmetric pair scaling enforces $F_{ij} = -F_{ji}$ algebraically to machine precision; the tradeoff is halving the filter's independent degrees of freedom and requiring central forces if exact *angular* momentum conservation is also desired.",
      takeaway: "Antisymmetric kernels, odd ball-to-cube maps, and symmetric pair normalization guarantee exact linear momentum conservation by construction.",
      formalization: {
        label: "Antisymmetric CConv Kernel Projection",
        formula: "G_{\\text{anti}}(u, v) = \\tfrac{1}{2}\\bigl(G(u, v) - G(-u, -v)\\bigr)",
        note: "Pair forces cancel identically across every neighbor pair in double precision when combined with odd $\\Lambda$ and symmetric scaling.",
        citations: ["prantl2022momentum", "ummenhofer2020cconv"]
      },
      microCheck: {
        question: "A student constrains a `4x4` `CConv` kernel to be strictly antisymmetric ($G(-u,-v) = -G(u,v)$) with an odd map $\\Lambda$, yet still divides each particle's aggregated force by its own local neighbor sum $a_N(i)$. Why does the zero-G puddle still drift sideways?",
        options: [
          "Because particle $i$ at the puddle's edge and particle $j$ in the interior have different neighbor crowding ($a_N(i) \\neq a_N(j)$), breaking $F_{ij} = -F_{ji}$",
          "Because the cubic radial window $a(r) = (1 - r^2/R^2)^3$ turns negative near the outer edge $r = R$",
          "Because dividing by $a_N(i)$ changes the ball-to-cube map $\\Lambda$ from odd to even",
          "Because stationary boundary wall particles apply gravity even when gravity is turned off"
        ],
        correctIndex: 0,
        hint: "If $F_{ij}$ is divided by $a_N(i)$ while the reverse push $F_{ji}$ is divided by $a_N(j)$, when does $F_{ij} + F_{ji}$ fail to equal zero?",
        explanation:
          "Exact cancellation requires both equal-and-opposite filter values and identical scalar multipliers for the pair $(i, j)$. Near a free surface, boundary droplets have fewer neighbors than interior droplets, so $a_N(i) \\neq a_N(j)$ breaks Newton's third law even with a perfectly antisymmetric kernel."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab110-q1",
      title: "Cubic Window Smoothness vs. Step Cutoff",
      question:
        "During a splashing simulation, particle $j$ drifts across the search cutoff $r = R$ of particle $i$. An engineer replaces `CConv`'s cubic window $a(r) = (1 - r^2/R^2)^3$ with a flat `0/1` indicator step function to save arithmetic ops. What mathematical and training failure appears?",
      options: [
        "Particles permanently lose conserved mass every time they exit the support ball",
        "Pair forces and backpropagation gradients jump discontinuously whenever a neighbor crosses $r = R$, injecting pop-in jitter and noisy training gradients",
        "The `4x4` kernel automatically satisfies antisymmetric conservation without odd mapping $\\Lambda$",
        "Spatial-hash neighbor search complexity degrades from $O(N \\cdot k)$ to $O(N^3)$"
      ],
      correctIndex: 1,
      hint: "How do the value and derivative at $r = 0.999 R$ versus $r = 1.001 R$ compare for a flat step function versus $(1 - r^2/R^2)^3$?",
      explanation:
        "The cubic window satisfies $a(R) = a'(R) = a''(R) = 0$ ($C^2$ continuity), so crossing the boundary injects zero force or gradient impulse. A flat `0/1` step creates Dirac-delta derivatives at $r = R$, destabilizing both rollouts and gradient descent."
    },
    {
      id: "lab110-q2",
      title: "What Breaks If the Ball-to-Cube Map Is Even",
      question:
        "Suppose a developer keeps an antisymmetric `4x4` kernel $G(-u,-v) = -G(u,v)$ and symmetric pair weights $w_{ij} = w_{ji}$, but accidentally replaces the odd ball-to-cube warp $\\Lambda$ with an *even* warp satisfying $\\Lambda(-\\mathbf{d}) = +\\Lambda(\\mathbf{d})$. What happens to pair force cancellation $F_{ij} + F_{ji}$?",
      options: [
        "Cancellation stays exact because $G$ is still antisymmetric",
        "Every pair force becomes identically zero because an even map collapses the ball to the origin",
        "Both directions look up the exact same grid cell $G(\\Lambda(\\mathbf{d}))$, making $F_{ij} = +F_{ji}$ instead of $-F_{ji}$ and doubling phantom momentum drift instead of canceling it",
        "The `4x4` grid turns into an Eulerian finite-volume mesh with zero discretization error"
      ],
      correctIndex: 2,
      hint: "If you substitute $\\Lambda(-\\mathbf{d}) = +\\Lambda(\\mathbf{d})$ into $F_{ji} = w_{ji} G(\\Lambda(-\\mathbf{d}))$ and add it to $F_{ij} = w_{ij} G(\\Lambda(\\mathbf{d}))$, do the two terms cancel or double?",
      explanation:
        "Newton's third law requires $G(\\Lambda(-\\mathbf{d})) = -G(\\Lambda(\\mathbf{d}))$, which composes an *odd* coordinate map $\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$ with an *antisymmetric* filter $G(-\\mathbf{u}) = -G(\\mathbf{u})$. Making $\\Lambda$ even maps $+\\mathbf{d}$ and $-\\mathbf{d}$ to the identical cell, yielding $F_{ij} + F_{ji} = 2 F_{ij} \\neq \\mathbf{0}$."
    },
    {
      id: "lab110-q3",
      title: "3D Compute Scaling of Continuous Convolutions",
      question:
        "In a 3D `CConv` particle fluid simulation at uniform density $\\rho_0$, an engineer doubles the search cutoff radius from $R$ to $2R$ to capture longer-range pressure waves in one layer. By roughly what factor does the number of pair interactions $O(N \\cdot k)$ grow?",
      options: [
        "It doubles (`2x`), because cutoff radius $R$ enters linearly in the cubic window",
        "It grows by roughly `8x`, because 3D ball volume and neighbor count scale as $k \\propto \\rho_0 R^3$",
        "It stays constant (`1x`), because the trainable kernel tensor stays fixed at `4x4x4`",
        "It shrinks by half (`0.5x`), because fewer stacked layers are required"
      ],
      correctIndex: 1,
      hint: "How does the volume $\\frac{4}{3}\\pi R^3$ of a 3D support sphere change when you replace $R$ with $2R$?",
      explanation:
        "Although the `4x4x4` kernel weight table stays fixed in size, the number of neighbors inside a 3D sphere grows as $(2R)^3 / R^3 = 8\\times$, multiplying spatial-hash lookups and pair accumulations eightfold. Practical 3D `CConv` models keep $R$ moderate and stack layers instead."
    },
    {
      id: "lab110-q4",
      title: "Why SPH Walls Use Stationary Boundary Particles",
      question:
        "In an SPH tank simulation, a developer deletes the stationary dark gray boundary particles along the floor and walls, keeping only geometric position reflection when a fluid dot touches the wall. What unphysical near-wall defect appears immediately?",
      options: [
        "Fluid particles exceed the speed of sound automatically upon touching the floor",
        "The ball-to-cube mapping $\\Lambda$ stops being differentiable inside the fluid interior",
        "DFSPH converts into an Eulerian finite-difference grid automatically",
        "Half of a near-wall particle's support ball lies in empty space, causing an artificial density deficit ($\\rho_i < \\rho_0$) that pulls droplets unphysically toward the wall"
      ],
      correctIndex: 3,
      hint: "When half of particle $i$'s smoothing circle sits outside the fluid with no boundary particles present, does $\\rho_i = \\sum_j m_j W(\\|\\mathbf{x}_i - \\mathbf{x}_j\\|, R)$ read too high or too low?",
      explanation:
        "Without stationary boundary particles contributing $m_b W(\\|\\mathbf{x}_i - \\mathbf{x}_b\\|, R)$ on the solid side of the kernel, near-wall fluid dots under-estimate local density ($\\rho_i \\ll \\rho_0$), producing spurious suction, sticking, and clumping along walls."
    },
    {
      id: "lab110-q5",
      title: "Why Tight Tait EOS Forces Tiny Explicit Time Steps",
      question:
        "A researcher tries to reduce density error in a weakly compressible Tait EOS solver ($p \\propto c_s^2 [(\\rho/\\rho_0)^7 - 1]$) by raising artificial sound speed $c_s$ by `10x` instead of switching to DFSPH. What numerical bottleneck hits immediately?",
      options: [
        "The explicit CFL stability bound $\\Delta t \\propto R / c_s$ forces a `10x` smaller time step, whereas DFSPH projects density and velocity divergence directly at much larger $\\Delta t$",
        "Raising $c_s$ increases fluid viscosity until the dam-break column freezes into a rigid solid",
        "Raising $c_s$ turns off Newton's third law between fluid-wall particle pairs",
        "Raising $c_s$ eliminates all neighbor searches and cuts compute time by `10x`"
      ],
      correctIndex: 0,
      hint: "In the acoustic Courant-Friedrichs-Lewy (CFL) step limit $\\Delta t \\le C \\, R / c_s$, what happens to the maximum stable time step when wave speed $c_s$ grows by `10x`?",
      explanation:
        "In explicit EOS SPH, stiffening the pressure spring raises the acoustic wave speed $c_s$, tightening the CFL stability limit $\\Delta t \\propto R / c_s$ inversely. DFSPH avoids stiff acoustic waves by solving two matrix-free constraint projections ($\\rho_i = \\rho_0$ and $\\nabla \\cdot \\mathbf{v} = 0$) per step."
    }
  ],
  diveDeeper: [
    {
      id: "dd-110-intro-1",
      slideIds: ["intro-0-overview", "intro-1-particles"],
      title: "Eulerian Grids vs. Lagrangian Particle Discretization",
      category: "theory",
      formula:
        "\\frac{D\\mathbf{v}}{Dt} = \\frac{\\partial \\mathbf{v}}{\\partial t} + (\\mathbf{v} \\cdot \\nabla)\\mathbf{v} = -\\frac{1}{\\rho}\\nabla p + \\nu \\nabla^2 \\mathbf{v} + \\mathbf{g}",
      markdown:
        "In Eulerian finite-volume CFD, discretizing nonlinear advection $(\\mathbf{v}\\cdot\\nabla)\\mathbf{v}$ across fixed cells introduces numerical dissipation that smears thin liquid sheets and splashing droplets, while requiring explicit free-surface tracking (VOF or level sets). Lagrangian SPH rides with material packets at velocity $\\mathbf{v}_i$, eliminating the advection term completely and conserving total mass identically since every particle holds fixed $m_i$ [@thuerey2021pbdl]. Edge case: particle disorder can trigger *tensile instability* (artificial clumping under negative pressure), and dynamic spatial-hash neighbor rebuilding dominates per-step runtime at $O(N \\cdot k)$ [@bender2015dfsph].",
      citations: ["thuerey2021pbdl", "bender2015dfsph"]
    },
    {
      id: "dd-110-intro-2",
      slideId: "intro-2-dfsph",
      title: "Why Tait EOS Requires Tiny Steps While DFSPH Projects Directly",
      category: "systems",
      formula:
        "p_{\\text{EOS}}(\\rho) = \\frac{\\rho_0 c_s^2}{7}\\left(\\left(\\frac{\\rho}{\\rho_0}\\right)^7 - 1\\right), \\qquad \\Delta t_{\\text{CFL}} \\le 0.4\\,\\frac{R}{c_s}",
      markdown:
        "Weakly compressible SPH (WCSPH) links density fluctuations to pressure via the stiff Tait equation of state; keeping relative density error $|\\Delta\\rho/\\rho_0| < 1\\%$ requires choosing artificial sound speed $c_s \\ge 10\\,v_{\\max}$, which severely restricts explicit CFL time steps $\\Delta t \\propto R / c_s$. `DFSPH` [@bender2015dfsph] replaces reactive springs with two matrix-free Jacobi/pressure iterations sharing one precomputed geometric stiffness factor $\\alpha_i$: a constant-density solve correcting $\\rho_i \\to \\rho_0$ and a divergence-free velocity solve enforcing $D\\rho_i/Dt = -\\rho_i \\nabla\\cdot\\mathbf{v}_i = 0$, permitting `5x` to `10x` larger steps without gelatinous bounce [@thuerey2021pbdl].",
      citations: ["bender2015dfsph", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-intro-3",
      slideId: "intro-3-cconv",
      title: "Smooth Support Windows and Spatial Hash Complexity in CConv",
      category: "architecture",
      formula:
        "a(r) = \\begin{cases} (1 - r^2/R^2)^3 & r < R \\\\ 0 & r \\ge R \\end{cases}, \\qquad a(R) = a'(R) = a''(R) = 0",
      markdown:
        "Ummenhofer et al. [@ummenhofer2020cconv] designed `CConv` (*DeepLagrangianFluids*) to bring grid-CNN speed to scattered fluid particles. Differentiating $a(r) = (1 - r^2/R^2)^3$ shows both $a'(r) = -6r(1-r^2/R^2)^2/R^2$ and $a''(r)$ vanish identically at $r = R$, ensuring $C^2$-smooth forces and well-behaved backpropagation gradients when particles cross the support boundary. Systems detail: GPU uniform-grid spatial hashing with cell width $R$ checks only $3^d$ (`9` in 2D, `27` in 3D) adjacent cells per particle, finding all $k$ neighbors in expected $O(N \\cdot k)$ time [@thuerey2021pbdl].",
      citations: ["ummenhofer2020cconv", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-intro-4",
      slideId: "intro-4-odd-map",
      title: "Why Ball-to-Cube Mapping Beats Full Edge MLPs on Throughput",
      category: "architecture",
      formula:
        "\\Lambda: \\mathcal{B}_R^d \\to [-1, 1]^d, \\qquad \\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d}), \\qquad \\text{Mem} \\propto 4^d C_{\\text{in}} C_{\\text{out}}",
      markdown:
        "General graph message-passing networks run a multi-layer perceptron on every directed edge $(i, j)$, allocating $O(N k C)$ intermediate edge activations that quickly saturate GPU memory when each 3D fluid particle has $k \\approx 40$ neighbors. `CConv` [@ummenhofer2020cconv] instead maps spherical offsets onto $[-1,1]^d$ via a continuous odd radial-to-cube warp $\\Lambda$ (using every corner cell of the filter without dead zero regions) and performs fused trilinear interpolation over a tiny $4^d$ learned weight tensor, matching GNN accuracy at a fraction of memory bandwidth and latency.",
      citations: ["ummenhofer2020cconv"]
    },
    {
      id: "dd-110-intro-5",
      slideId: "intro-5-momentum",
      title: "Why Resting Fluids Expose Tiny Momentum Asymmetries",
      category: "theory",
      formula:
        "\\mathbf{P}(T) = \\mathbf{P}(0) + \\Delta t \\sum_{t=0}^{T-1} \\sum_{i<j} \\bigl(F_{ij}^{(t)} + F_{ji}^{(t)}\\bigr)",
      markdown:
        "During short training clips of energetic splashes, gravity and wall collisions mask small per-step violations of $\\sum_{i<j} (F_{ij} + F_{ji}) = \\mathbf{0}$. Prantl et al. [@prantl2022momentum] showed that once a fluid settles into equilibrium over hundreds of frames, tiny systematic biases integrate linearly in time into unmistakable center-of-mass drift or continuous thermal-like jitter. Subtlety: enforcing $F_{ij} = -F_{ji}$ guarantees exact *linear* momentum conservation, whereas conserving *angular* momentum $\\sum_i \\mathbf{x}_i \\times F_i = \\mathbf{0}$ additionally requires forces to be strictly central ($F_{ij} \\parallel \\mathbf{x}_j - \\mathbf{x}_i$).",
      citations: ["prantl2022momentum"]
    },
    {
      id: "dd-110-step-1",
      slideId: "step-1-dfsph",
      title: "Stiffness Factors and Boundary Particle Density Completion",
      category: "systems",
      formula:
        "\\alpha_i = \\frac{\\rho_i}{\\left\\|\\sum_j m_j \\nabla_i W_{ij}\\right\\|^2 + \\sum_j \\left\\|m_j \\nabla_i W_{ij}\\right\\|^2}",
      markdown:
        "In `DFSPH` [@bender2015dfsph], deriving the linearized density change $\\Delta \\rho_i$ under a pressure impulse yields a single diagonal Jacobi preconditioner $\\alpha_i$ computed once per step from kernel gradients of both fluid neighbors and stationary wall particles. Subtlety: omitting wall particles $m_b$ creates an artificial density drop near solid walls ($\\rho_i < \\rho_0$) that causes droplets to stick or collapse into walls, while clamping negative pressure corrections ($\\kappa_i = \\max(0, \\dots)$) prevents artificial surface tension clumping at free surfaces.",
      citations: ["bender2015dfsph"]
    },
    {
      id: "dd-110-bridge-2",
      slideId: "bridge-110-cconv",
      title: "Connecting SPH Kernel Integrals to Learned Continuous Filters",
      category: "theory",
      formula:
        "A_i \\approx \\sum_j \\frac{m_j}{\\rho_j} A_j W(\\|\\mathbf{x}_i - \\mathbf{x}_j\\|, R) \\;\\longrightarrow\\; (f * g)(\\mathbf{x}_i)",
      markdown:
        "Classical SPH discretizes continuous spatial operators (density, pressure gradient, Laplacian viscosity) by convolving particle fields with fixed isotropic radial kernels $W(r, R)$ or $\\nabla W(r, R)$ [@bender2015dfsph]. `CConv` [@ummenhofer2020cconv] generalizes that exact quadrature stencil by replacing the hand-designed isotropic kernel with a trainable anisotropic vector-valued filter $g(\\Lambda(\\mathbf{x}_j - \\mathbf{x}_i))$ gated by $a(r)$, letting stacked layers learn both pressure-projection corrections and effective sub-grid viscosity directly from ground-truth particle trajectories.",
      citations: ["ummenhofer2020cconv", "bender2015dfsph"]
    },
    {
      id: "dd-110-step-2",
      slideId: "step-2-ball-query",
      title: "Support Radius Scaling and Receptive Field in 2D vs. 3D",
      category: "systems",
      formula:
        "k(R) \\propto \\rho_0 R^d \\implies \\text{Compute} = \\mathcal{O}(N R^d), \\qquad R_{\\text{eff}} = L \\cdot R",
      markdown:
        "Because enclosed neighbor count scales as $k \\propto R^d$, doubling cutoff radius $R$ raises interaction count by $4\\times$ in 2D and $8\\times$ in 3D, rapidly saturating GPU memory bandwidth and spatial-hash occupancy. Conversely, shrinking $R$ below `~2x` inter-particle spacing causes disconnected neighborhoods during violent splashes. Practical `CConv` architectures [@ummenhofer2020cconv] therefore set $R \\approx 3\\text{--}4.5$ particle spacings (`20` to `50` neighbors) and build wide elliptic pressure receptive fields $R_{\\text{eff}} = L \\cdot R$ by stacking $L$ layers [@thuerey2021pbdl].",
      citations: ["ummenhofer2020cconv", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-bridge-3",
      slideId: "bridge-110-momentum-audit",
      title: "Why Local Normalization a_N(i) Breaks Newton's Third Law",
      category: "theory",
      formula:
        "F_{ij} = \\frac{a(r_{ij})}{a_{\\mathcal{N}}(i)} g(\\Lambda(\\mathbf{d}_{ij})), \\qquad F_{ij} + F_{ji} = a(r_{ij}) g(\\Lambda(\\mathbf{d}_{ij}))\\!\\left(\\frac{1}{a_{\\mathcal{N}}(i)} - \\frac{1}{a_{\\mathcal{N}}(j)}\\right) \\neq \\mathbf{0}",
      markdown:
        "Even when the learned filter is strictly antisymmetric ($g(-\\mathbf{u}) = -g(\\mathbf{u})$) and $\\Lambda$ is strictly odd, dividing particle $i$'s sum by its own local crowding factor $a_{\\mathcal{N}}(i) = \\sum_k a(r_{ik})$ leaves a nonzero residual proportional to $a_{\\mathcal{N}}(i)^{-1} - a_{\\mathcal{N}}(j)^{-1}$ for every surface-to-interior pair where $a_{\\mathcal{N}}(i) \\neq a_{\\mathcal{N}}(j)$. Replacing asymmetric $1/a_{\\mathcal{N}}(i)$ with a constant factor or symmetric pair weight $w_{ij} = (a_{\\mathcal{N}}(i) a_{\\mathcal{N}}(j))^{-1/2}$ restores exact algebraic cancellation [@prantl2022momentum].",
      citations: ["prantl2022momentum"]
    },
    {
      id: "dd-110-step-3",
      slideId: "step-3-phantom-drift",
      title: "Diagnostics: Zero-G Puddle Audits for Learned Physics Engines",
      category: "systems",
      formula:
        "\\epsilon_{\\text{mom}} = \\left\\|\\sum_{i=1}^{N} m_i \\mathbf{a}_i^{\\text{pred}}\\right\\|_2, \\qquad \\Delta \\mathbf{x}_{\\text{CoM}}(T) \\approx \\frac{1}{2} \\frac{\\epsilon_{\\text{mom}}}{M_{\\text{tot}}} T^2",
      markdown:
        "One-step validation MSE on high-energy dam breaks frequently hides systematic symmetry drift because gravitational acceleration dwarfs $\\epsilon_{\\text{mom}} / M_{\\text{tot}}$ over a single frame. Under free-running equilibrium rollouts, however, a constant residual acceleration shifts the center of mass quadratically as $\\frac{1}{2} a_{\\text{err}} T^2$. An isolated zero-gravity resting puddle audit isolates $\\epsilon_{\\text{mom}} = \\|\\sum F\\|_2$ with zero boundary contamination, serving as a fast unit test before deploying learned particle engines into robotics or graphics loops [@prantl2022momentum; @thuerey2021pbdl].",
      citations: ["prantl2022momentum", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-step-4",
      slideId: "step-4-antisymmetric-fix",
      title: "Antisymmetric Continuous Convolutions and Exact Conservation",
      category: "architecture",
      formula:
        "\\sum_{i} \\sum_{j \\in \\mathcal{N}(i)} w_{ij}\\, h_{\\text{sym}}(f_i, f_j)\\, g_{\\text{anti}}(\\Lambda(\\mathbf{x}_j - \\mathbf{x}_i)) = \\mathbf{0}",
      markdown:
        "Prantl et al. [@prantl2022momentum] prove that exact linear momentum conservation inside `CConv` [@ummenhofer2020cconv] requires four simultaneous ingredients: (1) antisymmetric filter projection $g_{\\text{anti}}(\\mathbf{u}) = \\frac{1}{2}(g(\\mathbf{u}) - g(-\\mathbf{u}))$, (2) strictly odd ball-to-cube warp $\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$, (3) symmetric scalar pair weights $w_{ij} = w_{ji}$, and (4) symmetric pair features $h_{\\text{sym}}(f_i, f_j) = h_{\\text{sym}}(f_j, f_i)$ (such as $f_i + f_j$ instead of $f_j$ alone). Every interacting pair then cancels algebraically down to IEEE-754 summation roundoff (`< 1e-13`).",
      citations: ["prantl2022momentum", "ummenhofer2020cconv"]
    }
  ],
  initSim(params): Lab110Sim {
    const sim: Lab110Sim = {
      tank: initSphTank(64),
      probeX: 0.34,
      probeY: 0.32,
      kernel: buildDefaultCconvKernel(),
      cconvRes: { fx: [], fy: [], netFx: 0, netFy: 0, netMomentumErr: 0, avgNeighbors: 0 }
    };
    refreshCconv(sim, params);
    return sim;
  },
  stepSim(sim, dt, params) {
    stepSphTank(sim.tank, dt, {
      radius: clamp(Number(params.radius ?? 0.22), 0.1, 0.34),
      solver: String(params.solver ?? "dfsph") === "dfsph" ? "dfsph" : "compressible",
      convMode: String(params.convMode ?? "unconstrained") === "antisymmetric" ? "antisymmetric" : "unconstrained",
      gravity: clamp(Number(params.gravity ?? 1.4), 0, 2.5),
      restState: Boolean(params.restState)
    });
    refreshCconv(sim, params);
  },
  resetSim(sim, params) {
    sim.tank = initSphTank(64);
    refreshCconv(sim, params);
  },
  getHud(sim, params): HudMetric[] {
    const res = refreshCconv(sim, params);
    return [
      { label: "Density Err", value: `${(sim.tank.densityErr * 100).toFixed(1)}%`, tone: sim.tank.densityErr < 0.08 ? "green" : "orange" },
      { label: "Div Proxy", value: sim.tank.divErr.toFixed(2), tone: String(params.solver) === "dfsph" ? "green" : "amber" },
      { label: "Neighbors", value: res.avgNeighbors.toFixed(1), tone: "blue" },
      { label: "||ΣF|| Drift", value: res.netMomentumErr <= 1e-6 ? "0.00" : res.netMomentumErr.toFixed(2), tone: res.netMomentumErr <= 1e-6 ? "green" : "red" }
    ];
  },
  getHandles(safe, state): DragHandle[] {
    const stage = String(state.canvasStage ?? "cconv");
    if (stage === "tank") return [];
    const panels = computeResponsiveTwoPanels(safe, true, true, { pad: 12, gap: 10, leftFrac: 0.56 });
    const { side, x0, y0 } = tankSquareGeom(panels.left, true);
    return [{ id: "ball-probe", x: x0 + state.sim.probeX * side, y: y0 + (1 - state.sim.probeY) * side, radius: 11, label: "Probe R" }];
  },
  onDrag(handleId, ctx: PointerCtx, sim: Lab110Sim) {
    if (handleId === "ball-probe") {
      const panels = computeResponsiveTwoPanels(ctx.safe, true, true, { pad: 12, gap: 10, leftFrac: 0.56 });
      const { side, x0, y0 } = tankSquareGeom(panels.left, true);
      sim.probeX = clamp((ctx.x - x0) / side, 0.08, 0.92);
      sim.probeY = clamp(1 - (ctx.y - y0) / side, 0.08, 0.85);
    }
  },
  draw(ctx, safe, state: LabRenderState<Lab110Sim>) {
    refreshCconv(state.sim, state.params);
    const stage = String(state.canvasStage ?? "cconv");
    const showRight = stage === "cconv";
    const panels = computeResponsiveTwoPanels(safe, true, showRight, { pad: 12, gap: 10, leftFrac: 0.56 });
    drawTankPanel(ctx, toSafeRect(panels.left, safe), state.sim, state.params, showRight);
    if (showRight) {
      drawCconvKernelPanel(ctx, toSafeRect(panels.right, safe), state.sim, state.params);
    }
    const handles = this.getHandles?.(safe, state) ?? [];
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        active: state.activeHandle === h.id,
        hovered: state.hoveredHandle === h.id,
        accent: isHandleFocused(state, h.id) ? PALETTE.orange : PALETTE.blue,
        bounds: tankInnerRect(panels.left)
      });
    }
    if (showRight) {
      const innerLeft = tankInnerRect(panels.left);
      if (innerLeft.h >= 135) {
        drawBadge(ctx, "Drag Probe R over droplets", innerLeft.x + innerLeft.w * 0.5, innerLeft.y + 8, PALETTE.blue, {
          bounds: innerLeft
        });
      }
    }
  },
  Inspector: Lab110Inspector
};
