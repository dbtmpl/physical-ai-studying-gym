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
    if (res.netMomentumErr > 1e-4) {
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
      body: "Labs 1.1 through 1.9 used **Eulerian** fixed grids watching fluid flow past stationary cells. When pouring honey or releasing a **dam break** (a raised water column collapsing against a wall), droplets scatter everywhere and blur on fixed cells. **Lagrangian particle methods** ride directly *with* the water: each colored dot is a fluid packet carrying velocity and density `ρ` (relative to target **rest density `ρ₀`**), bounded by stationary dark gray **wall boundary particles**.",
      callout: "Colors measure local compression: blue marks loose droplets, red marks squished fluid packets.",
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
      body: "A simple **Equation of State (`EOS`)** (such as Tait EOS) turns particle overlap into a spring pressure `p(ρ)` *after* particles already squish together, letting the column bob like gelatin (an **artificial solver compressibility artifact**). **Divergence-Free Smoothed Particle Hydrodynamics (`DFSPH`)** runs two iterative projections (constant density and divergence-free velocity), keeping **Div Proxy** (average rate neighbors rush together) and volume drift near zero.",
      callout: "Watch Density Err and Div Proxy drop sharply when switching from Soft EOS to DFSPH.",
      presetPatch: { solver: "dfsph", convMode: "antisymmetric", radius: 0.22, gravity: 1.4, restState: false },
      canvasStage: "tank",
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-cconv",
      kicker: "Point-Cloud Convolutions",
      title: "Continuous Convolutions: Support Ball & Smooth Window",
      body: "Standard **CNNs** require rigid pixel neighbors (`left`, `right`, `up`, `down`), which do not exist in swirling particle clouds. **Continuous Convolutions (`CConv`)** gather the `k` neighbors inside a dashed **ball of radius `R`** (`O(N·k)` cost, colored orange on screen) and weight each by the smooth cubic window `a(r) = (1 − r²/R²)³` (bottom-right curve) so particles enter and leave smoothly with zero pop-in jerk.",
      callout: "Raising R gathers more neighbors smoothly along a(r), which vanishes gently to zero at r = R.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-odd-map",
      kicker: "Ball-to-Cube Kernel",
      title: "Odd Ball-to-Cube Map Λ & Trainable 4×4 Kernel",
      body: "How does `CConv` run a regular filter on scattered orange neighbors? It applies an **odd sign-preserving map `Λ(−d) = −Λ(d)`** (flipping relative offset `d = x_j − x_i` flips the output sign) to warp the circular ball onto the square **`4×4` trainable kernel** on the right. Black dots mark where each orange neighbor lands for bilinear/trilinear lookup; blue cells hold negative learned weights and red/orange cells hold positive weights.",
      callout: "With R = 0.28, watch more black neighbor dots populate the 4×4 kernel cells.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.28, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-momentum",
      kicker: "Newton's Third Law",
      title: "Pair Normalization a_N(i) & Antisymmetric Kernels",
      body: "An isolated zero-G puddle must exert zero net force on itself (`F_ij = −F_ji`). Unconstrained kernels violate `G(−d) = −G(d)`, AND dividing by each particle's local neighbor sum **`a_N(i) = Σ_j a(r_ij)`** breaks symmetry whenever crowding differs (`a_N(i) ≠ a_N(j)`), spawning the red phantom drift arrow `||ΣF|| > 0` (a **neural artifact**). **Antisymmetric `CConv`** locks opposite `4×4` indices (`G[3−r][3−c] = −G[r][c]`) with odd `Λ` and constant pair scaling so `ΣF = 0`.",
      callout: "Even a symmetric kernel drifts if unequal crowding a_N(i) ≠ a_N(j) breaks pair cancellation.",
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
      title: "Switch Soft EOS to Divergence-Free SPH (DFSPH)",
      body: "Real water resists squeezing nearly completely, yet naive particle simulators let crashing waves bounce like gelatin. Watch the dam-break water column hit the right wall on screen: compressible **Soft EOS** (Equation of State) turns overlap into spring pressure *only after* dots squish together, creating orange/red compression clumps. Switch **Particle Pressure Solver** to **DFSPH** (Divergence-Free Smoothed Particle Hydrodynamics), which runs both constant-density and divergence-free velocity projections to hold **Density Err** and **Div Proxy** tightly near zero.",
      tryPrompt: "Switch Particle Pressure Solver to DFSPH and compare Density Error and Div Proxy in the HUD.",
      presetPatch: { solver: "compressible", convMode: "unconstrained", radius: 0.22, gravity: 1.4, restState: false },
      canvasStage: "tank",
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      visibleControls: ["solver", "gravity"],
      goal: {
        prompt: "Enable DFSPH pressure projection",
        check: (_sim, p) => String(p.solver) === "dfsph",
        progressText: (_sim, p) => `Solver: ${String(p.solver).toUpperCase()}`
      },
      whyExplanation:
        "DFSPH enforces much stiffer incompressibility and damps relative normal approaching velocity between particle pairs, keeping density closer to rest ρ₀ without mushy gelatinous oscillations.",
      takeaway: "DFSPH prevents compressible clumping in particle fluids by enforcing both constant density and low velocity divergence.",
      formalization: {
        label: "SPH Density Estimate",
        formula: "\\rho_i = \\sum_{j} m_j\\, W(\\|x_i - x_j\\|, R) + \\sum_{b \\in \\text{wall}} m_b\\, W(\\|x_i - x_b\\|, R)",
        note: "Here W(||x_i − x_j||, R) is the smoothing kernel, m_j is fluid particle mass, and m_b is stationary wall particle mass preventing density deficits near walls.",
        citations: ["bender2015dfsph"]
      }
    },
    {
      id: "step-2-ball-query",
      title: "Drag the Neighborhood Ball Across the Fluid",
      bridgePages: [
        {
          id: "bridge-110-cconv",
          kicker: "Concept Bridge",
          title: "From Physics Particles to Continuous Convolutions",
          body: "Step 1 simulated real SPH pressure forces. Now look at the right panel: a **Continuous Convolution (`CConv`)** learns fluid updates directly on irregular particle clouds (`O(N·k)` for `k` neighbors). Dragging the dashed ball on the left maps every orange neighbor inside `R` through the **odd sign-preserving map `Λ(−d) = −Λ(d)`** onto **black dots** inside the **`4×4` kernel grid** (blue = negative weights, red/orange = positive weights).",
          callout: "Notice how a(r) drops smoothly to zero at radius R so particles leave the neighborhood without jumping.",
          presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 1.0, restState: false },
          canvasStage: "cconv",
          hudIndices: [2, 3]
        }
      ],
      body: "Unlike pixel grids, splashing droplets lack fixed left/right neighbors, so **Continuous Convolutions (`CConv`)** gather nearby particles inside a dashed **ball-query search radius `R`**. Raising `R` captures a larger **neighbor count `k`** (orange dots, costing `O(N·k)` work) and sends each offset through the odd ball-to-cube map `Λ` into the **continuous `4×4` kernel** (black dots reading interpolated bilinear weights: blue negative, red/orange positive). Raise **Search Radius `R >= 0.26`** and drag **Probe R** across droplets to inspect the live `4×4` remap weights.",
      tryPrompt: "Raise Search Radius R >= 0.26 (and optionally drag Probe R) so the kernel integrates a fuller local neighborhood.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.14, gravity: 1.0, restState: false },
      canvasStage: "cconv",
      focusHandles: ["ball-probe"],
      autoPlay: true,
      visibleControls: ["radius"],
      goal: {
        prompt: "Raise Search Radius R >= 0.26",
        check: (_sim, p) => Number(p.radius) >= 0.26,
        progressText: (_sim, p) => `R = ${Number(p.radius).toFixed(2)}`
      },
      whyExplanation:
        "Widening support captures smoother local gradients and longer-range pressure coupling across sparse splashes, stabilizing force predictions when droplets separate. However, neighbor gathering scales linearly with average crowding as O(N·k), so choosing too huge a ball multiplies memory bandwidth and runtime sharply without proportional physical fidelity.",
      takeaway: "CConv weights neighbors with smooth cubic falloff and maps the support ball onto a compact trainable 4×4 grid.",
      formalization: {
        label: "Normalized Continuous Convolution",
        formula: "(f * g)(x) = \\frac{1}{a_{\\mathcal{N}}} \\sum_{i \\in \\mathcal{N}(x, R)} a(x_i, x)\\, f(x_i)\\, g(\\Lambda(x_i - x))",
        note: "Cubic window a(x_i, x) = (1 − ||Δx||²/R²)³ vanishes smoothly at r = R.",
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
          title: "The Zero-G Resting Puddle Test & Pair Normalization a_N(i)",
          body: "Next we put `CConv` through a strict physics audit: turning **gravity off (`Zero-G`)** leaves an isolated fluid puddle suspended in mid-tank. By Newton's 3rd law (`F_ij = −F_ji`), an isolated puddle can never accelerate itself. Yet even if weights match, dividing particle `i` by its own local neighbor sum **`a_N(i) = Σ_j a(r_ij)`** breaks cancellation whenever particle `i` and `j` have different neighbor crowding (`a_N(i) ≠ a_N(j)`).",
          callout: "Toggle Zero-G Resting Audit ON in the next step to reveal the phantom red net force arrow ||ΣF|| > 0.",
          presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: false },
          canvasStage: "cconv",
          hudIndices: [2, 3]
        }
      ],
      body: "Set **Zero-G Resting Audit** on (`Resting`): with gravity turned off, the isolated puddle suspended in mid-tank should exert **zero net force** (`ΣF = 0`). Look at the red arrow and `Drift ||ΣF||` pill below the tank! Because the unconstrained `4×4` kernel violates `G(−d) = −G(d)` and divides by asymmetric neighbor sum `a_N(i)`, it generates a **phantom sideways force** out of thin air.",
      tryPrompt: "Toggle Zero-G Resting Audit to Resting with Unconstrained CConv active to verify ||ΣF|| > 0.05.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: false },
      canvasStage: "cconv",
      autoPlay: true,
      visibleControls: ["restState", "convMode"],
      goal: {
        prompt: "Enable Resting Audit with Unconstrained CConv to reveal phantom ΣF ≠ 0",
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
        "Even small asymmetries between G(Δx) and −G(−Δx), or dividing pair forces by particle-specific sums 1/a_N(i) ≠ 1/a_N(j), break Newton's 3rd law and inject fake linear momentum.",
      takeaway: "Unconstrained learned particle kernels leak momentum even in isolated zero-gravity resting states.",
      formalization: {
        label: "Newton's Third Law Condition",
        formula: "F_{ij} = -F_{ji} \\;\\Longrightarrow\\; \\sum_{i} \\sum_{j \\neq i} F_{ij} = \\mathbf{0}",
        note: "Any mismatch in either kernel sign OR pair normalization breaks exact cancellation.",
        citations: ["prantl2022momentum"]
      }
    },
    {
      id: "step-4-antisymmetric-fix",
      title: "Restore Exact Momentum Conservation",
      body: "In Step 3, unconstrained `CConv` pushed the resting puddle sideways artificially. Now switch **CConv Kernel Symmetry** to **Antisymmetric**: opposite cells inside the `4×4` kernel lock to equal-and-opposite values (`G[3−r][3−c] = −G[r][c]`), the disk-to-square map `Λ` is strictly odd (`Λ(−d) = −Λ(d)`), and pair normalization is constant. Watch the red drift arrow disappear and `||ΣF||` collapse below `10⁻¹³`!",
      tryPrompt: "Switch CConv Kernel Symmetry to Antisymmetric to zero out net momentum drift.",
      presetPatch: { solver: "dfsph", convMode: "unconstrained", radius: 0.24, gravity: 0.0, restState: true },
      canvasStage: "cconv",
      autoPlay: true,
      visibleControls: ["convMode", "radius"],
      goal: {
        prompt: "Enable Antisymmetric CConv so ||ΣF|| < 1e-12",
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
        "Because odd Λ(−d) = −Λ(d), antisymmetric G(−u, −v) = −G(u, v), symmetric falloff a(r_ij) = a(r_ji), and constant normalization cancel every pair (i, j) against (j, i), total internal force vanishes identically to floating-point precision.",
      takeaway: "Antisymmetric kernels + odd ball-to-cube maps + symmetric pair normalization guarantee exact momentum conservation by construction.",
      formalization: {
        label: "Antisymmetric CConv Kernel Projection",
        formula: "G_{\\text{anti}}(u, v) = \\tfrac{1}{2}\\bigl(G(u, v) - G(-u, -v)\\bigr)",
        note: "Pair forces cancel identically across every neighbor pair in double precision.",
        citations: ["prantl2022momentum", "ummenhofer2020cconv"]
      },
      microCheck: {
        question: "Why isn't forcing G(−u, −v) = −G(u, v) alone enough to conserve momentum if you still multiply each particle's output by 1 / a_N(i)?",
        options: [
          "Because particle i and particle j generally have different neighbor counts, so a_N(i) ≠ a_N(j) breaks F_ij = −F_ji.",
          "Because cubic window weights are negative near r = R.",
          "Because dividing by a_N(i) converts Lagrangian particles back to an Eulerian grid.",
          "Because boundary walls have infinite mass in zero gravity."
        ],
        correctIndex: 0,
        hint: "Check whether F_ij = −F_ji holds when pair (i, j) is divided by a_N(i) while pair (j, i) is divided by a_N(j).",
        explanation:
          "Unless both particles share the exact same symmetric pair scaling, unequal neighbor densities give a_N(i) ≠ a_N(j), breaking exact pair cancellation even with a perfectly antisymmetric kernel."
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab110-q1",
      title: "Cubic Falloff Purpose",
      question: "Why does CConv multiply neighbor features by a(r) = (1 − r²/R²)³ inside the support ball?",
      options: [
        "To push particles outward whenever density falls too low.",
        "To smoothly send a particle's weight to zero at r = R, avoiding discontinuous jumps as neighbors enter or leave.",
        "To eliminate the need for a 4×4 kernel grid.",
        "To force every particle to move at constant speed."
      ],
      correctIndex: 1,
      hint: "Evaluate a(r) right at r = 0.999 R versus r = 1.001 R.",
      explanation:
        "Both a(r) and its first two derivatives vanish at r = R, ensuring smooth gradients and zero pop-in artifacts as particles cross the neighborhood boundary."
    },
    {
      id: "lab110-q2",
      title: "Ball-to-Cube Mapping Λ",
      question: "What role does the mapping Λ play in Continuous Convolutions (CConv)?",
      options: [
        "It sorts particles by y-coordinate for gravity integration.",
        "It enforces Dirichlet boundary temperatures at tank walls.",
        "It maps relative 3D/2D ball offsets onto a unit cube so trainable weights sit in a compact regular grid (like 4×4 or 4×4×4).",
        "It computes the SVD of the particle Jacobian."
      ],
      correctIndex: 2,
      hint: "Think about how bilinear or trilinear lookup indexes a small regular weight array.",
      explanation:
        "Λ warps the spherical neighborhood ball onto a unit cube, letting CConv store far fewer weights than an MLP edge network while remaining fast and interpolatable."
    },
    {
      id: "lab110-q3",
      title: "Real Liquid vs. Unconstrained Drift",
      question: "When an unconstrained CConv model makes an isolated zero-G puddle slide sideways on its own, what caused that motion?",
      options: [
        "Quantum thermal drift present in real water.",
        "A neural-architecture symmetry artifact where F_ij ≠ −F_ji creates non-zero net momentum.",
        "Barometric air pressure pulling the droplets.",
        "Exact conservation of angular momentum."
      ],
      correctIndex: 1,
      hint: "Check Newton's 3rd law for isolated internal forces with no external push.",
      explanation:
        "No isolated real fluid can accelerate its own center of mass. Sideways drift is a pure learned-kernel artifact caused by asymmetric filter weights and/or unequal neighbor normalizations."
    },
    {
      id: "lab110-q4",
      title: "Boundary Wall Particles",
      question: "Why do SPH fluid tanks line solid walls with stationary boundary particles?",
      options: [
        "To let fluid particles tunnel through walls cleanly.",
        "To reduce the total number of neighbor searches to zero.",
        "To turn Lagrangian particles into finite-volume cells.",
        "To avoid artificial density deficits near walls and supply smooth repulsive containment."
      ],
      correctIndex: 3,
      hint: "What happens to the density sum ρ_i when half of a particle's ball lies outside an empty wall?",
      explanation:
        "Near an empty boundary, missing neighbors make ρ_i drop sharply below ρ₀, causing fluid to stick or pull unevenly toward walls. Ghost/boundary particles complete the kernel support and push fluid back cleanly."
    },
    {
      id: "lab110-q5",
      title: "DFSPH vs. Soft EOS",
      question: "How does DFSPH improve upon simple compressible equation-of-state (EOS) SPH solvers?",
      options: [
        "DFSPH allows unlimited density compression before reacting.",
        "DFSPH enforces both constant density and divergence-free velocities, preventing springy clumping and enabling larger stable steps.",
        "DFSPH removes all particle neighbor searches completely.",
        "DFSPH replaces viscosity with random Gaussian noise."
      ],
      correctIndex: 1,
      hint: "Recall what the letters D and F stand for in DFSPH.",
      explanation:
        "Divergence-Free SPH pairs a constant-density solver with a divergence-free velocity projection, eliminating gelatinous bounce artifacts common in weak-spring EOS formulations."
    }
  ],
  diveDeeper: [
    {
      id: "dd-110-cconv-arch",
      title: "DeepLagrangianFluids (CConv) Efficiency",
      category: "architecture",
      markdown:
        "Ummenhofer et al. [@ummenhofer2020cconv] showed compact `4³` spatial kernels with ball-to-cube mapping `Λ` match or beat heavy message-passing GNNs on fluid splashes with significantly fewer parameters and faster inference, while remaining fully differentiable for inverse viscosity recovery.",
      citations: ["ummenhofer2020cconv", "thuerey2021pbdl"]
    },
    {
      id: "dd-110-prantl",
      title: "Exact Momentum Conservation in Resting Fluids",
      category: "theory",
      markdown:
        "Prantl et al. [@prantl2022momentum] demonstrated that resting liquids expose tiny asymmetry errors because simulations run far longer to settle than training unrolls. Antisymmetric kernels plus symmetric pair normalization guarantee `Σ F_i = 0` strictly at every step.",
      formula: "\\sum_i \\sum_{j \\in \\mathcal{N}(i)} w(\\|x_{ij}\\|)\\, g_{\\text{anti}}(\\Lambda(x_{ij})) = \\mathbf{0}",
      citations: ["prantl2022momentum"]
    },
    {
      id: "dd-110-dfsph",
      title: "DFSPH Dual Pressure Projection",
      category: "systems",
      markdown:
        "Bender & Koschier [@bender2015dfsph] combine two lightweight iterative solvers per particle step: a constant-density solver that stops volume drift and a divergence-free solver that damps approaching particle velocity. Together they allow larger time steps than stiff Tait EOS springs with fast spatial hash neighbor queries.",
      citations: ["bender2015dfsph", "thuerey2021pbdl"]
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
      { label: "||ΣF|| Drift", value: res.netMomentumErr < 1e-12 ? "0.00" : res.netMomentumErr.toFixed(2), tone: res.netMomentumErr < 1e-12 ? "green" : "red" }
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
