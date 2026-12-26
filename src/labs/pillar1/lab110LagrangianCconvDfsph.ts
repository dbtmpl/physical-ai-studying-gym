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
      id: "intro-1-particles",
      kicker: "Meshless Fluids",
      title: "Why Splashing Liquids Break Fixed Eulerian Grids",
      body: "Pouring honey into a bowl or dropping a column of water inside a glass tank sends thin sheets and droplets flying in every direction. Earlier CFD labs used an **Eulerian** grid, meaning fixed stationary cells watching fluid pass by like traffic cameras on a highway. When real liquid splashes wildly across empty air, fixed cells blur sharp droplets and waste memory tracking huge empty boxes.\n\n**Lagrangian particle methods** flip that viewpoint completely by riding directly along with the liquid itself. On screen right now is a 2D **dam break**, where a tall water block collapses under gravity against a tank wall. Each colored dot is a moving fluid packet carrying velocity and local **density** $\\rho$ compared to its target **rest density** $\\rho_0$ (blue marks loose droplets, red marks squeezed fluid). Stationary dark gray dots line the container walls so fluid particles feel smooth solid boundaries instead of sticking or leaking. Next, we see why naive spring-like particle forces make water bounce unnaturally like gelatin.",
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
      body: "Slide 1 showed how Lagrangian particles track wild splashes naturally without a fixed mesh. Real liquid water is nearly **incompressible**, meaning you cannot squeeze a sealed bottle of water into a smaller volume. A simple particle method called **Equation of State (EOS)** waits until particles already overlap, then pushes them apart with a pressure spring $p(\\rho)$. That delay lets the collapsing column squish and bob like soft gelatin, a pure **solver compressibility artifact** rather than real water physics.\n\n**Divergence-Free Smoothed Particle Hydrodynamics (DFSPH)** replaces those mushy springs with two fast iterative projections at every time step. The first projection corrects positions so density $\\rho$ stays pinned near $\\rho_0$ (shrinking **Density Err** in the HUD). The second projection removes approaching relative velocities between neighbors so the **Div Proxy** (average rate particles rush together) stays close to zero. Next, we ask how a neural network can learn these particle interactions without a fixed pixel grid.",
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
      body: "Slide 2 showed how physics-based DFSPH enforces incompressible splashes on moving particles. Suppose we want a neural network to learn fluid dynamics straight from particle clouds. Standard **Convolutional Neural Networks (CNNs)** fail here because they expect fixed pixel neighbors (`left`, `right`, `up`, `down`), which simply do not exist inside swirling water droplets.\n\n**Continuous Convolutions (CConv)** generalize filters to scattered particles. Around any probe particle, `CConv` draws a dashed **support ball** of **search radius** $R$ and gathers the $k$ nearby orange neighbors inside it in $O(N \\cdot k)$ time. Each neighbor's contribution is multiplied by the smooth cubic window $a(r) = (1 - r^2 / R^2)^3$, plotted at the bottom right. Because $a(r)$ and its slope drop gently to zero right at the ball's edge $r = R$, particles enter and leave the neighborhood smoothly with zero sudden pop-in jerk. Next, we see how `CConv` looks up learnable filter weights for scattered offsets.",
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
      body: "Slide 3 gathered orange neighbor particles inside a circular ball of radius $R$ and weighted them smoothly by distance. Now comes the clever architectural question: how do you evaluate a fast, compact learnable filter at arbitrary continuous offsets $\\mathbf{d} = \\mathbf{x}_j - \\mathbf{x}_i$ without running a heavy neural network on every single particle pair?\n\n`CConv` stores its learnable weights on a tiny regular **`4x4` grid** (or `4x4x4` in 3D), shown on the right panel where blue cells hold negative weights and red or orange cells hold positive weights. To index that square grid from a circular ball, it applies a smooth geometric warp $\\Lambda$ called a **ball-to-cube map**. Crucially, $\\Lambda$ is **odd** (sign-preserving), meaning flipping an offset to $-\\mathbf{d}$ flips its mapped square coordinate to $-\\Lambda(\\mathbf{d})$. Black dots on the right show exactly where each orange fluid neighbor lands for smooth bilinear lookup. Next, we expose a hidden physics violation that breaks ordinary unconstrained `CConv` layers.",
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
      body: "Imagine floating a quiet puddle of water in zero gravity with no external push. By **Newton's third law**, every internal push that particle $i$ exerts on neighbor $j$ must be met by an equal and opposite push ($F_{ij} = -F_{ji}$), so the puddle's total net force $\\sum F$ must equal zero. An isolated real liquid can never accelerate itself sideways out of thin air.\n\nLook at the red arrow and `Drift` readout on screen: an unconstrained `CConv` kernel breaks that law in two ways, creating a pure **neural-architecture artifact**. First, its learned `4x4` weights do not satisfy opposite-cell symmetry $G(-\\mathbf{d}) = -G(\\mathbf{d})$. Second, dividing each particle's output by its own local crowding sum $a_N(i) = \\sum_j a(r_{ij})$ breaks cancellation whenever two neighbors sit in differently crowded spots ($a_N(i) \\neq a_N(j)$). **Antisymmetric CConv** locks opposite kernel cells to exact negatives ($G[3-r][3-c] = -G[r][c]$) and pairs odd $\\Lambda$ with symmetric scaling so $\\sum F = 0$ identically. Now you will test every piece hands-on.",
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
      body: "Watch the dam-break column slam into the right tank wall under the starting **Soft EOS** solver. Because an equation of state only reacts with spring pressure *after* dots already overlap, packets squish into bright red compression clumps and rebound like gelatin, driving **Density Err** and **Div Proxy** upward in the HUD.\n\nReal liquid water resists compression almost instantaneously instead of bouncing like jelly. Switch the **Particle Pressure Solver** to the incompressible dual-projection method so constant-density and divergence-free velocity corrections hold both HUD errors tightly down while the wave crashes cleanly.",
      tryPrompt: "Replace the springy compressible solver with the incompressible dual-projection solver and watch Density Err and Div Proxy drop in the HUD.",
      presetPatch: { solver: "compressible", convMode: "unconstrained", radius: 0.22, gravity: 1.4, restState: false },
      canvasStage: "tank",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      visibleControls: ["solver", "gravity"],
      goal: {
        prompt: "Eliminate the springy compressibility artifact by activating the divergence-free particle pressure solver.",
        hint: "Look at the Particle Pressure Solver control and switch away from Soft EOS to DFSPH.",
        check: (_sim, p) => String(p.solver) === "dfsph",
        progressText: (_sim, p) => `Solver: ${String(p.solver).toUpperCase()}`
      },
      whyExplanation:
        "You just traded reactive spring repulsion for explicit dual-constraint projection. By correcting both particle overlap (restoring rest density $\\rho_0$) and inward relative velocity between neighbors at every step, DFSPH suppresses mushy compression waves and lets particle fluids remain crisp and stable at larger time steps.",
      takeaway: "DFSPH prevents compressible clumping in particle fluids by enforcing both constant density and low velocity divergence.",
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
          body: "Step 1 stabilized real SPH fluid motion inside the tank. Now look at the newly opened right-hand panel: instead of hand-coded physics rules, a **Continuous Convolution (CConv)** learns fluid force updates directly from scattered particle clouds in $O(N \\cdot k)$ time for $k$ neighbors.\n\nEvery orange fluid particle inside the dashed probe circle on the left passes through the odd ball-to-cube map $\\Lambda$ and appears as a **black dot** inside the **`4x4` trainable kernel grid** on the right (blue cells are negative weights, red or orange cells are positive). Meanwhile, the cubic window $a(r)$ at the bottom right smoothly fades weights to zero at radius $R$. Next, you will expand the probe's reach across splashing droplets.",
          callout: "Notice how a(r) drops gently to zero at radius R so particles enter and exit the filter smoothly without popping.",
          presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 1.0, restState: false },
          canvasStage: "cconv",
          hudIndices: [2, 3]
        }
      ],
      body: "Right now, the dashed search ball around **Probe R** starts quite tight, capturing only a tiny handful of orange neighbors. In a splashing liquid, an overly narrow support ball leaves sparse droplets isolated, starving the `4x4` continuous filter of enough local velocity and density samples to estimate smooth pressure gradients.\n\nExpand the neighborhood reach with **Search Radius (R)** until the probe gathers a well-populated local cluster of droplets (watch both the `Neighbors` HUD readout and the black dots filling the `4x4` kernel cells on the right). Drag **Probe R** across dense regions and splashing edges to see how local particle layouts map continuously through $\\Lambda$ into interpolated weights.",
      tryPrompt: "Widen the neighborhood ball so the continuous filter integrates a well-populated cluster of fluid neighbors, and drag **Probe R** across the tank to inspect the `4x4` kernel lookup.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.14, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      focusHandles: ["ball-probe"],
      autoPlay: true,
      visibleControls: ["radius"],
      goal: {
        prompt: "Expand the ball-query support into a dense local neighborhood so the `4x4` continuous kernel samples across multiple rings of fluid particles.",
        hint: "Increase Search Radius (R) well into the upper half of its slider range and watch the average Neighbors count climb as more black dots populate the 4x4 grid.",
        check: (_sim, p) => Number(p.radius) >= 0.26,
        progressText: (_sim, p) => `R = ${Number(p.radius).toFixed(2)}`
      },
      whyExplanation:
        "Enlarging the support radius smooths out noisy local density fluctuations and bridges sparse gaps during violent splashes, giving the interpolated `4x4` filter a reliable view of surrounding flow gradients. The engineering tradeoff is compute cost: neighbor search and aggregation scale as $O(N \\cdot k)$, where $k$ grows like $R^2$ in 2D ($R^3$ in 3D), so oversized balls quickly saturate GPU memory bandwidth.",
      takeaway: "Continuous Convolutions weight neighbors with smooth cubic falloff and warp the support ball onto a compact trainable 4x4 grid.",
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
          body: "Step 2 showed how `CConv` maps particle neighborhoods into fast learnable filters. Now we put that neural architecture through a strict conservation audit: turn gravity off (**Zero-G**) and suspend an isolated resting puddle in the middle of the tank. Because no external wall or gravity pushes the puddle, **Newton's third law** ($F_{ij} = -F_{ji}$) guarantees zero net internal force ($\\sum F = 0$).\n\nUnconstrained `CConv` fails this simple physical sanity check in two ways. Arbitrary weights violate $G(-\\mathbf{d}) = -G(\\mathbf{d})$, and dividing each particle's sum by its own local neighbor weight $a_N(i) = \\sum_j a(r_{ij})$ breaks symmetry whenever crowding varies across the puddle ($a_N(i) \\neq a_N(j)$). Next, you will trigger this zero-G audit to observe the phantom drift directly.",
          callout: "In the next step, switch into the zero-G resting puddle test to reveal the red phantom net-force arrow.",
          presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: false },
          canvasStage: "cconv",
          hudIndices: [2, 3]
        }
      ],
      body: "Gravity is already set to zero, yet the dam-break tank is still sloshing from wall contact. To isolate pure internal neural forces from boundary collisions, switch the tank into the **Zero-G Resting Audit** configuration while keeping the **Unconstrained** kernel active.\n\nOnce the fluid sits suspended as a motionless puddle in mid-tank, a real liquid must have exact zero net force ($\\sum F = 0$). Look closely at the red arrow inside the tank and the `Drift` readout below it: unconstrained `CConv` invents a nonzero sideways push out of thin air, exposing a classic learned-physics violation.",
      tryPrompt: "Place the tank into the isolated zero-gravity resting configuration with the unconstrained kernel active to expose the artificial phantom net force.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: false },
      canvasStage: "cconv",
      autoPlay: true,
      visibleControls: ["restState", "convMode"],
      goal: {
        prompt: "Run the isolated zero-G resting puddle audit under the unconstrained kernel to reveal a nonzero phantom net force.",
        hint: "Toggle Zero-G Resting Audit on while leaving CConv Kernel Symmetry set to Unconstrained so the red net-force arrow appears.",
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
        "You just caught a neural fluid surrogate breaking Newton's third law in broad daylight. Without opposite-cell weight symmetry and matched pairwise scaling, particle $i$ pushes neighbor $j$ harder than $j$ pushes back on $i$, creating a residual net impulse that makes a supposedly stationary liquid drift across the container over long rollouts.",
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
      body: "Step 3 exposed how an unconstrained learned kernel accelerates an isolated resting puddle sideways. Trying to fix that leak with only a soft training loss penalty still leaves small residual errors that compound over thousands of settling frames.\n\nInstead, we can bake Newton's third law straight into the network architecture. Switch **CConv Kernel Symmetry** to enforce antisymmetric weight pairing ($G[3-r][3-c] = -G[r][c]$) together with the odd ball-to-cube warp $\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$ and symmetric constant pair normalization. Watch the `4x4` matrix cells lock into mirror-opposite colors, the red drift arrow vanish, and net momentum drift collapse to floating-point zero.",
      tryPrompt: "Enforce antisymmetric pairwise kernel structure on the resting puddle so opposite forces cancel identically and phantom drift disappears.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: true },
      canvasStage: "cconv",
      autoPlay: true,
      visibleControls: ["convMode", "radius"],
      goal: {
        prompt: "Eliminate phantom momentum drift completely by enforcing exact antisymmetric pair conservation on the resting puddle.",
        hint: "Change CConv Kernel Symmetry from Unconstrained to Antisymmetric and inspect opposite cells in the 4x4 grid.",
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
        "Enforcing structural symmetry guarantees conservation by algebra rather than hoping optimization converges perfectly. Because the radial window is symmetric ($a(r_{ij}) = a(r_{ji})$), the coordinate warp is odd ($\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$), the filter is antisymmetric ($G(-u,-v) = -G(u,v)$), and pair scaling is identical for both particles, every pair contribution $(i,j)$ cancels $(j,i)$ down to machine roundoff.",
      takeaway: "Antisymmetric kernels, odd ball-to-cube maps, and symmetric pair normalization guarantee exact momentum conservation by construction.",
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
        hint: "Compare the force $F_{ij}$ scaled by $1/a_N(i)$ against the reverse force $F_{ji}$ scaled by $1/a_N(j)$ for a surface-interior pair.",
        explanation:
          "Exact cancellation requires both equal-and-opposite filter values and identical scalar multipliers for the pair $(i, j)$. Near a free surface, boundary droplets have fewer neighbors than interior droplets, so $a_N(i) \\neq a_N(j)$ breaks Newton's third law even with a perfectly antisymmetric kernel."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab110-q1",
      title: "Why CConv Uses a Smooth Cubic Falloff Window",
      question:
        "During a splashing simulation, particle $j$ moves smoothly across the search-ball boundary at $r = R$ of particle $i$. What artifact would appear if `CConv` replaced $a(r) = (1 - r^2/R^2)^3$ with a flat `0/1` indicator step function?",
      options: [
        "Particles would lose their mass permanently once they left the ball",
        "Forces and gradients would jump discontinuously every time a neighbor crossed $r = R$, causing jittery pop-in artifacts and unstable training",
        "The `4x4` kernel grid would become strictly antisymmetric automatically",
        "Neighbor search complexity would jump from $O(N \\cdot k)$ to $O(N^3)$"
      ],
      correctIndex: 1,
      hint: "Compare the weight at $r = 0.999 R$ versus $r = 1.001 R$ for a flat step function versus $(1 - r^2/R^2)^3$.",
      explanation:
        "The cubic window $a(r) = (1 - r^2/R^2)^3$ and its first two derivatives vanish smoothly at $r = R$. A flat step function turns neighbor forces on and off abruptly at the cutoff, injecting noisy spikes into both physics rollouts and backpropagation gradients."
    },
    {
      id: "lab110-q2",
      title: "Role of the Odd Ball-to-Cube Map",
      question:
        "Why does `CConv` warp relative neighbor vectors $\\mathbf{d} = \\mathbf{x}_j - \\mathbf{x}_i$ through an odd ball-to-cube map $\\Lambda$ instead of indexing a regular square kernel directly with raw Euclidean coordinates?",
      options: [
        "To sort particles vertically by height so gravity can be computed in one pass",
        "To convert Lagrangian particle trajectories into fixed Eulerian finite-volume cells",
        "To fill all corners of a compact trainable `4x4` (or `4x4x4`) grid efficiently while preserving sign reversal $\\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})$ for momentum symmetry",
        "To eliminate the need for any radial search cutoff $R$"
      ],
      correctIndex: 2,
      hint: "Think about what happens to corner cells of a cube inscribed around a sphere, and what symmetry property antisymmetric kernels require.",
      explanation:
        "Warping the spherical neighborhood ball onto the full unit cube puts every grid cell of the compact `4x4` or `4x4x4` filter to work without wasted corners, and keeping $\\Lambda$ strictly odd ensures opposite offsets map to opposite grid locations."
    },
    {
      id: "lab110-q3",
      title: "Real Liquid vs. Learned Phantom Drift",
      question:
        "You deploy a trained unconstrained `CConv` fluid surrogate on an isolated puddle floating in zero gravity, and after 200 frames the entire puddle glides steadily to the right. What caused that motion?",
      options: [
        "Real water exhibits subtle Brownian drift whenever gravity is absent",
        "A neural-architecture symmetry artifact where asymmetric pair forces ($F_{ij} \\neq -F_{ji}$) generate fake net linear momentum",
        "Atmospheric pressure gradients from the empty air surrounding the tank",
        "Exact conservation of kinetic energy transferring rotation into translation"
      ],
      correctIndex: 1,
      hint: "Apply Newton's third law to internal forces inside a closed system with zero external force.",
      explanation:
        "No isolated physical liquid can move its own center of mass without an external push. Sideways drift is strictly a learned-filter artifact caused by violating opposite-pair cancellation in kernel weights or neighbor normalization."
    },
    {
      id: "lab110-q4",
      title: "Why SPH Walls Use Stationary Boundary Particles",
      question:
        "In a particle tank simulation, what goes wrong near the solid floor and walls if you remove the stationary dark gray boundary particles and only reflect fluid positions geometrically?",
      options: [
        "Fluid particles speed up past the speed of sound automatically",
        "The ball-to-cube mapping $\\Lambda$ stops being differentiable in the tank center",
        "DFSPH turns into an Eulerian finite-difference grid",
        "Fluid particles near the wall miss half of their support ball, creating artificial low-density deficits that cause uneven sticking and clumping"
      ],
      correctIndex: 3,
      hint: "Evaluate the density sum $\\rho_i = \\sum_j m_j W(\\|x_i - x_j\\|, R)$ when half of particle $i$'s circle sits inside an empty wall.",
      explanation:
        "Without stationary wall particles filling the solid side of the smoothing circle, near-wall fluid particles sum far fewer neighbors, making $\\rho_i$ drop artificially below $\\rho_0$ and pulling droplets unphysically toward the boundary."
    },
    {
      id: "lab110-q5",
      title: "DFSPH vs. Soft EOS Pressure Solvers",
      question:
        "A dam-break simulation using a weak equation-of-state (Soft EOS) spring solver shows waves compressing noticeably and bouncing like gelatin. How does DFSPH remove that artifact?",
      options: [
        "DFSPH enforces both a constant-density projection and a divergence-free velocity projection at each step, stopping compression before particles pile up",
        "DFSPH increases viscosity until the liquid freezes into a solid block",
        "DFSPH replaces all pairwise neighbor interactions with a single global average velocity",
        "DFSPH disables gravity whenever particle density rises above rest density $\\rho_0$"
      ],
      correctIndex: 0,
      hint: "Recall the two distinct constraints enforced iteratively inside Divergence-Free SPH.",
      explanation:
        "Soft EOS reacts only after particles overlap, causing springy oscillations unless tiny time steps are used. DFSPH iteratively projects out both density drift ($\\rho \\approx \\rho_0$) and approaching velocity divergence, achieving crisp incompressibility at larger steps."
    }
  ],
  diveDeeper: [
    {
      id: "dd-110-intro-1",
      slideId: "intro-1-particles",
      title: "Eulerian Grids vs. Lagrangian Particle Discretization",
      category: "theory",
      formula:
        "\\frac{D\\mathbf{v}}{Dt} = \\frac{\\partial \\mathbf{v}}{\\partial t} + (\\mathbf{v} \\cdot \\nabla)\\mathbf{v} = -\\frac{1}{\\rho}\\nabla p + \\nu \\nabla^2 \\mathbf{v} + \\mathbf{g}",
      markdown:
        "In Eulerian CFD, advection $(\\mathbf{v}\\cdot\\nabla)\\mathbf{v}$ across fixed cells introduces numerical diffusion that blurs free surfaces, thin liquid sheets, and splashing droplets. Lagrangian Smoothed Particle Hydrodynamics (SPH) tracks fluid packets moving at velocity $\\mathbf{v}_i$, eliminating nonlinear grid advection completely while conserving mass trivially because every particle carries fixed mass $m_i$ [@thuerey2021pbdl]. The tradeoff is dynamic neighbor searching ($O(N \\cdot k)$ via spatial hashing) every step.",
      citations: ["thuerey2021pbdl", "bender2015dfsph"]
    },
    {
      id: "dd-110-intro-2",
      slideId: "intro-2-dfsph",
      title: "Why Tait EOS Requires Tiny Steps While DFSPH Projects Directly",
      category: "systems",
      formula:
        "p_{\\text{EOS}}(\\rho) = B\\left(\\left(\\frac{\\rho}{\\rho_0}\\right)^7 - 1\\right) \\quad \\text{vs.} \\quad \\frac{D\\rho}{Dt} = -\\rho\\,\\nabla \\cdot \\mathbf{v} = 0",
      markdown:
        "Weakly compressible SPH (WCSPH) uses a stiff Tait equation of state $p(\\rho)$ with artificial sound speed $c_s$; reducing density error below `1%` requires huge $c_s$, which forces tiny explicit CFL time steps $\\Delta t \\propto R / c_s$. `DFSPH` [@bender2015dfsph] replaces stiff springs with two lightweight matrix-free Jacobi/pressure iterations per step: one enforcing $\\rho_i = \\rho_0$ and another enforcing $\\dot{\\rho}_i = 0$ (divergence-free velocity), eliminating gelatinous oscillation while allowing much larger time steps.",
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
        "Ummenhofer et al. [@ummenhofer2020cconv] introduced `CConv` (*DeepLagrangianFluids*) to bring CNN efficiency to unstructured particle clouds. Weighting each neighbor by the cubic polynomial window $a(r)$ guarantees $C^2$ continuity at the cutoff radius $R$, preventing gradient spikes during training when particles cross the boundary. Using uniform grid spatial hashing, finding all neighbors within radius $R$ runs in expected $O(N \\cdot k)$ time on GPUs.",
      citations: ["ummenhofer2020cconv", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-intro-4",
      slideId: "intro-4-odd-map",
      title: "Why Ball-to-Cube Mapping Beats Full Edge MLPs on Throughput",
      category: "architecture",
      formula:
        "\\Lambda: \\mathcal{B}_R^d \\to [-1, 1]^d, \\qquad \\Lambda(-\\mathbf{d}) = -\\Lambda(\\mathbf{d})",
      markdown:
        "General message-passing graph networks evaluate a multi-layer perceptron on every directed particle edge $(i, j)$, creating heavy activation memory and latency when each particle has $k \\approx 30$ to $60$ neighbors. `CConv` [@ummenhofer2020cconv] maps relative ball offsets onto $[-1,1]^d$ via a continuous odd radial-to-cube warp $\\Lambda$ and performs simple trilinear (or bilinear in 2D) interpolation over a compact $4^d$ tensor of learned weights, matching or beating GNN accuracy at a fraction of the compute.",
      citations: ["ummenhofer2020cconv"]
    },
    {
      id: "dd-110-intro-5",
      slideId: "intro-5-momentum",
      title: "Why Resting Fluids Expose Tiny Momentum Asymmetries",
      category: "theory",
      formula:
        "\\mathbf{P}(T) = \\mathbf{P}(0) + \\Delta t \\sum_{t=0}^{T-1} \\sum_i \\sum_{j \\in \\mathcal{N}(i)} F_{ij}^{(t)}",
      markdown:
        "During short training rollouts of dramatic splashes, gravity and wall impacts dominate small symmetry errors. Prantl et al. [@prantl2022momentum] showed that once a fluid tries to settle at rest over hundreds or thousands of steps, tiny systematic asymmetries $\\sum_i F_i \\neq \\mathbf{0}$ integrate into unmistakable center-of-mass drift or artificial jitter. Enforcing $F_{ij} = -F_{ji}$ structurally guarantees exact linear momentum conservation at every single step.",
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
        "In `DFSPH` [@bender2015dfsph], each particle precomputes a single geometric stiffness factor $\\alpha_i$ from the kernel gradients of both fluid neighbors and stationary wall particles. Including wall particle mass $m_b$ in both $\\rho_i$ and $\\alpha_i$ prevents near-wall density deficits (which otherwise make fluid stick artificially to solid walls) and allows both the constant-density solver and the divergence-free velocity solver to reuse the exact same neighbor list.",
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
        "Classic SPH approximates differential operators by summing neighbor quantities weighted by a fixed analytic radial kernel $W(r, R)$ or its gradient $\\nabla W$. `CConv` [@ummenhofer2020cconv] generalizes that exact stencil: it replaces the fixed analytic kernel with a data-driven anisotropic spatial filter $g(\\Lambda(\\mathbf{x}_j - \\mathbf{x}_i))$ modulated by the radial window $a(r)$, allowing a few stacked layers to learn pressure, viscosity, and boundary responses end-to-end.",
      citations: ["ummenhofer2020cconv", "bender2015dfsph"]
    },
    {
      id: "dd-110-step-2",
      slideId: "step-2-ball-query",
      title: "Support Radius Scaling and Receptive Field in 2D vs. 3D",
      category: "systems",
      formula:
        "k(R) \\propto \\rho_0 R^d \\implies \\text{Compute} = \\mathcal{O}(N R^d)",
      markdown:
        "Because particle count inside a ball scales as $R^2$ in 2D and $R^3$ in 3D, doubling the search radius multiplies neighbor interactions by $8\\times$ in 3D. Practical `CConv` networks [@ummenhofer2020cconv] therefore keep $R$ moderate (roughly $2\\times$ to $4.5\\times$ particle spacing, targeting `20` to `50` neighbors) and build wider pressure-wave receptive fields by stacking multiple `CConv` layers rather than blowing up a single ball radius.",
      citations: ["ummenhofer2020cconv", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-bridge-3",
      slideId: "bridge-110-momentum-audit",
      title: "Why Local Normalization a_N(i) Breaks Newton's Third Law",
      category: "theory",
      formula:
        "F_{ij} = \\frac{a(r_{ij})}{a_{\\mathcal{N}}(i)} g(\\Lambda(\\mathbf{d}_{ij})), \\qquad a_{\\mathcal{N}}(i) \\neq a_{\\mathcal{N}}(j) \\implies F_{ij} + F_{ji} \\neq \\mathbf{0}",
      markdown:
        "Even when the filter itself is strictly antisymmetric ($g(-\\mathbf{u}) = -g(\\mathbf{u})$) and $\\Lambda$ is odd, normalizing each particle's output by its own local neighbor sum $a_{\\mathcal{N}}(i) = \\sum_k a(r_{ik})$ destroys exact cancellation whenever particle $i$ sits near a free surface (few neighbors) and particle $j$ sits in the interior (many neighbors). Replacing $1/a_{\\mathcal{N}}(i)$ with a constant or symmetric pair weight $w_{ij} = w_{ji}$ restores exact cancellation [@prantl2022momentum].",
      citations: ["prantl2022momentum"]
    },
    {
      id: "dd-110-step-3",
      slideId: "step-3-phantom-drift",
      title: "Diagnostics: Zero-G Puddle Audits for Learned Physics Engines",
      category: "systems",
      formula:
        "\\epsilon_{\\text{mom}} = \\left\\|\\sum_{i=1}^{N} m_i \\mathbf{a}_i^{\\text{pred}}\\right\\|_2",
      markdown:
        "Standard one-step MSE validation on splashing clips can look deceptively low even when a particle network leaks significant momentum. Running an isolated zero-gravity resting puddle audit measures $\\epsilon_{\\text{mom}} = \\|\\sum F\\|_2$ directly with zero external forces present, cleanly separating true physical dynamics from artificial symmetry violations before deploying a learned simulator into long-horizon robotics or graphics loops [@prantl2022momentum].",
      citations: ["prantl2022momentum", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-step-4",
      slideId: "step-4-antisymmetric-fix",
      title: "Antisymmetric Continuous Convolutions and Exact Conservation",
      category: "architecture",
      formula:
        "\\sum_{i} \\sum_{j \\in \\mathcal{N}(i)} w_{ij}\\, g_{\\text{anti}}(\\Lambda(\\mathbf{x}_j - \\mathbf{x}_i)) = \\mathbf{0}, \\quad w_{ij} = w_{ji}",
      markdown:
        "Prantl et al. [@prantl2022momentum] enforce exact linear momentum conservation inside `CConv` by projecting kernel weights onto the antisymmetric subspace $g_{\\text{anti}}(\\mathbf{u}) = \\frac{1}{2}(g(\\mathbf{u}) - g(-\\mathbf{u}))$, using an odd ball-to-cube mapping $\\Lambda$, and combining symmetric neighbor pair features $h_{ij} = h_{ji}$ with symmetric pair weights $w_{ij} = w_{ji}$. Every interacting pair cancels algebraically to machine precision (`< 1e-13`), enabling indefinitely stable resting fluids.",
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
