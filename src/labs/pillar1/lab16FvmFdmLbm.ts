import React from "react";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  SafeRect
} from "../../types/lab";
import {
  PALETTE,
  clamp,
  divergingColor,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  lerp,
  viridis
} from "../../components/canvasPrimitives";
import {
  D2Q9_CS2,
  D2Q9_CX,
  D2Q9_CY,
  D2Q9_WEIGHTS,
  compute3DLbmVramBudget,
  createD2Q9Sim,
  evaluateFourCellFvmVsFdm,
  probeD2Q9Node,
  rebuildD2Q9SolidMask,
  resetD2Q9Fields,
  stepD2Q9,
  type D2Q9Mode,
  type D2Q9State
} from "../../sim/cfdDiscretization";

export type Lab16Mode = "fvm_fdm" | "lbm" | "vram_trap";

export interface FvmFdmLbmSim {
  vertexX: number;
  vertexY: number;
  probeFaceIdx: number;
  fvmShowAudit: boolean;
  lbm: D2Q9State;
  lbmProbeX: number; // lattice coords [2..45]
  lbmProbeY: number; // lattice coords [2..21]
  voxelMmOverride: number | null;
  lastParamVoxelMm: number;
  lastTau: number;
  lastUInlet: number;
  lastLbmChannel: D2Q9Mode;
  phase: number;
}

function insetSafe(safe: SafeRect, margin = 16): SafeRect {
  const x = safe.x + margin;
  const y = safe.y + margin;
  const w = Math.max(120, safe.w - margin * 2);
  const h = Math.max(120, safe.h - margin * 2);
  return {
    x,
    y,
    w,
    h,
    cx: x + w * 0.5,
    cy: y + h * 0.5,
    fullW: safe.fullW,
    fullH: safe.fullH
  };
}

function getLab16Panels(outer: SafeRect, mode: Lab16Mode, showAudit: boolean) {
  const gap = outer.w < 460 ? 8 : 12;
  if (mode === "fvm_fdm") {
    if (!showAudit) {
      return {
        topBox: { x: outer.x, y: outer.y, w: outer.w, h: outer.h },
        botBox: null
      };
    }
    const topFrac = outer.w < 460 ? 0.56 : 0.68;
    const topH = Math.max(96, Math.floor((outer.h - gap) * topFrac));
    const botY = outer.y + topH + gap;
    return {
      topBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
      botBox: { x: outer.x, y: botY, w: outer.w, h: Math.max(84, outer.h - topH - gap) }
    };
  }
  const topFrac = mode === "lbm" ? (outer.w < 460 ? 0.58 : 0.66) : outer.w < 460 ? 0.54 : 0.60;
  const topH = Math.max(96, Math.floor((outer.h - gap) * topFrac));
  const botY = outer.y + topH + gap;
  return {
    topBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
    botBox: { x: outer.x, y: botY, w: outer.w, h: Math.max(80, outer.h - topH - gap) }
  };
}

function innerFromPanel(box: { x: number; y: number; w: number; h: number }, fullW: number, fullH: number): SafeRect {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH ? 8 : isNarrowW ? 10 : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 30 : 34;
  const ix = box.x + pad;
  const iy = box.y + headerH;
  const iw = Math.max(40, box.w - pad * 2);
  const ih = Math.max(36, box.h - headerH - pad);
  return { x: ix, y: iy, w: iw, h: ih, cx: ix + iw * 0.5, cy: iy + ih * 0.5, fullW, fullH };
}

function getEffectiveVoxelMm(sim: FvmFdmLbmSim, params: LabParams): number {
  const p = Number(params.voxelMm ?? 1.8);
  if (Math.abs(p - sim.lastParamVoxelMm) > 1e-6) {
    sim.voxelMmOverride = null;
    sim.lastParamVoxelMm = p;
  }
  return clamp(sim.voxelMmOverride ?? p, 0.2, 6.0);
}

function syncLbmParams(sim: FvmFdmLbmSim, params: LabParams): void {
  const tau = clamp(Number(params.tau ?? 0.62), 0.53, 1.5);
  const uInlet = clamp(Number(params.uInlet ?? 0.095), 0.02, 0.15);
  const lbmChannel: D2Q9Mode =
    String(params.lbmChannel ?? "cylinder") === "poiseuille" ? "poiseuille" : "cylinder";

  let needMaskReset = false;
  if (lbmChannel !== sim.lastLbmChannel) {
    sim.lbm.mode = lbmChannel;
    sim.lastLbmChannel = lbmChannel;
    needMaskReset = true;
  }
  if (Math.abs(tau - sim.lastTau) > 1e-5) {
    sim.lbm.tau = tau;
    sim.lastTau = tau;
  }
  if (Math.abs(uInlet - sim.lastUInlet) > 1e-5) {
    sim.lbm.uInlet = uInlet;
    sim.lastUInlet = uInlet;
  }
  if (needMaskReset) {
    rebuildD2Q9SolidMask(sim.lbm);
    resetD2Q9Fields(sim.lbm);
    stepD2Q9(sim.lbm, lbmChannel === "poiseuille" ? 180 : 60);
  }
}

const Lab16Inspector: React.FC<LabInspectorProps<FvmFdmLbmSim>> = ({
  sim,
  params
}) => {
  const mode = String(params.mode ?? "fvm_fdm") as Lab16Mode;

  if (mode === "fvm_fdm") {
    const res = evaluateFourCellFvmVsFdm(sim.vertexX, sim.vertexY);
    const W = 264;
    const H = 128;
    const barX = 86;
    const rightMargin = 58;
    const barMaxW = W - barX - rightMargin;
    const barW = (val: number) =>
      val <= 1e-15
        ? 0
        : clamp(((Math.log10(Math.max(1e-16, val)) + 16) / 16) * barMaxW, 3, barMaxW);

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
        "Global Conservation Drift (log₁₀ |∑F_cell − F_∂Ω|)"
      ),
      React.createElement(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "8px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        React.createElement(
          "text",
          {
            x: 10,
            y: 24,
            fontSize: "9.5",
            fontWeight: "600",
            fill: PALETTE.green,
            fontFamily: "ui-monospace, monospace"
          },
          "FVM (Gauss)"
        ),
        React.createElement("rect", {
          x: 86,
          y: 14,
          width: barW(res.fvmGlobalConservationError),
          height: 14,
          rx: 4,
          fill: PALETTE.green
        }),
        React.createElement(
          "text",
          {
            x: 256,
            y: 24,
            textAnchor: "end",
            fontSize: "9",
            fill: PALETTE.ink,
            fontFamily: "ui-monospace, monospace"
          },
          res.fvmGlobalConservationError.toExponential(1)
        ),
        React.createElement(
          "text",
          {
            x: 10,
            y: 52,
            fontSize: "9.5",
            fontWeight: "600",
            fill: PALETTE.red,
            fontFamily: "ui-monospace, monospace"
          },
          "FDM (Chain)"
        ),
        React.createElement("rect", {
          x: 86,
          y: 42,
          width: barW(res.fdmGlobalConservationError),
          height: 14,
          rx: 4,
          fill: res.fdmGlobalConservationError < 1e-6 ? PALETTE.blue : PALETTE.red
        }),
        React.createElement(
          "text",
          {
            x: 256,
            y: 52,
            textAnchor: "end",
            fontSize: "9",
            fill: PALETTE.ink,
            fontFamily: "ui-monospace, monospace"
          },
          res.fdmGlobalConservationError.toExponential(2)
        ),
        React.createElement("line", {
          x1: 10,
          y1: 68,
          x2: 254,
          y2: 68,
          stroke: PALETTE.line
        }),
        res.internalFaces.map((face, idx) =>
          React.createElement(
            "text",
            {
              key: idx,
              x: 10,
              y: 83 + idx * 12,
              fontSize: "8.5",
              fill: PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            `Face ${face.cellA}↔${face.cellB}: +${face.fluxAtoB.toFixed(3)} / ${face.fluxBtoA.toFixed(3)} (Δ=${face.pairCancelError.toExponential(0)})`
          )
        )
      )
    );
  }

  if (mode === "lbm") {
    const probe = probeD2Q9Node(sim.lbm, sim.lbmProbeX, sim.lbmProbeY);
    const W = 264;
    const H = 134;
    const padL = 26;
    const padR = 8;
    const maxF = 0.85;
    const baseY = 98;
    const plotH = 82;
    const bw = (W - padL - padR) / 9;

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
        `D2Q9 Populations f₀..f₈ @ (${probe.ix}, ${probe.iy})`
      ),
      React.createElement(
        "svg",
        {
          viewBox: `0 0 ${W} ${H}`,
          style: {
            width: "100%",
            height: "auto",
            background: "#f8fafc",
            borderRadius: "8px",
            border: `1px solid ${PALETTE.line}`
          }
        },
        React.createElement("line", {
          x1: padL,
          y1: baseY,
          x2: W - padR,
          y2: baseY,
          stroke: PALETTE.line,
          strokeWidth: 1
        }),
        [0, 0.4, 0.8].map((tickVal) => {
          const ty = baseY - (tickVal / maxF) * plotH;
          return React.createElement(
            "text",
            {
              key: tickVal,
              x: padL - 4,
              y: ty + 3,
              textAnchor: "end",
              fontSize: "8",
              fill: PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            tickVal === 0 ? "0" : tickVal.toFixed(1)
          );
        }),
        probe.f.map((fq, q) => {
          const x = padL + q * bw;
          const isNeg = fq < 0;
          const hF = isNeg
            ? clamp((-fq / maxF) * plotH, 2, 10)
            : (clamp(fq, 0, maxF) / maxF) * plotH;
          const hEq = (clamp(probe.fEq[q], 0, maxF) / maxF) * plotH;
          return React.createElement(
            "g",
            { key: q },
            React.createElement("rect", {
              x: x + 2,
              y: isNeg ? baseY : baseY - hF,
              width: bw * 0.44,
              height: hF,
              rx: 2,
              fill: isNeg ? PALETTE.red : PALETTE.blue
            }),
            React.createElement("rect", {
              x: x + bw * 0.5,
              y: baseY - hEq,
              width: bw * 0.38,
              height: hEq,
              rx: 2,
              fill: PALETTE.orange,
              opacity: 0.78
            }),
            React.createElement(
              "text",
              {
                x: x + bw * 0.48,
                y: 117,
                textAnchor: "middle",
                fontSize: "8.5",
                fill: PALETTE.sub,
                fontFamily: "ui-monospace, monospace"
              },
              `f${q}`
            )
          );
        }),
        React.createElement(
          "text",
          {
            x: padL,
            y: 129,
            fontSize: "8.2",
            fill: PALETTE.blue,
            fontFamily: "ui-monospace, monospace"
          },
          "■ f_q (streamed)"
        ),
        React.createElement(
          "text",
          {
            x: 136,
            y: 129,
            fontSize: "8.2",
            fill: PALETTE.orange,
            fontFamily: "ui-monospace, monospace"
          },
          "■ f_q^eq (BGK target)"
        )
      ),
      React.createElement(
        "div",
        {
          style: {
            fontSize: "10px",
            color: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          }
        },
        `w₀=4/9 · w₁₋₄=1/9 · w₅₋₈=1/36 · ν=${(D2Q9_CS2 * (sim.lbm.tau - 0.5)).toFixed(4)}`
      )
    );
  }

  // Mode C: 3D VRAM / y+ trap inspector
  const reExp = clamp(Number(params.reynoldsExp ?? 6.5), 5.0, 7.2);
  const voxMm = getEffectiveVoxelMm(sim, params);
  const budget = compute3DLbmVramBudget({
    voxelSizeMm: voxMm,
    reynolds: Math.pow(10, reExp)
  });

  const W = 264;
  const H = 134;
  const logMin = Math.log10(0.5);
  const logMax = Math.log10(200000);
  const logFrac = (gb: number) =>
    clamp((Math.log10(Math.max(0.5, gb)) - logMin) / (logMax - logMin), 0, 1);
  const barSpan = 224;
  const capX = 20 + logFrac(24) * barSpan;
  const lbmW = clamp(logFrac(budget.vramGbFp32) * barSpan, 4, barSpan);
  const fvmW = clamp(logFrac(budget.fvmVramGb) * barSpan, 4, barSpan);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      "24 GB GPU VRAM Envelope: Uniform 3D LBM vs Stretched FVM"
    ),
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      React.createElement("line", {
        x1: capX,
        y1: 12,
        x2: capX,
        y2: 96,
        stroke: PALETTE.red,
        strokeDasharray: "4 3",
        strokeWidth: 1.5
      }),
      React.createElement(
        "text",
        {
          x: Math.min(220, capX + 4),
          y: 20,
          fontSize: "8.5",
          fontWeight: "700",
          fill: PALETTE.red,
          fontFamily: "ui-monospace, monospace"
        },
        "24 GB Limit"
      ),
      React.createElement(
        "text",
        {
          x: 20,
          y: 36,
          fontSize: "9",
          fill: PALETTE.ink,
          fontFamily: "ui-monospace, monospace"
        },
        `Uniform D3Q19 (Δx=${voxMm.toFixed(2)} mm · y⁺=${Math.round(budget.yPlusUniform)})`
      ),
      React.createElement("rect", {
        x: 20,
        y: 42,
        width: lbmW,
        height: 15,
        rx: 4,
        fill: budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
      }),
      React.createElement(
        "text",
        {
          x: 20,
          y: 72,
          fontSize: "9",
          fill: PALETTE.ink,
          fontFamily: "ui-monospace, monospace"
        },
        `Stretched FVM (4.5M cells · y⁺=${budget.fvmYPlus.toFixed(2)})`
      ),
      React.createElement("rect", {
        x: 20,
        y: 78,
        width: fvmW,
        height: 15,
        rx: 4,
        fill: PALETTE.green
      }),
      [
        [1, "1G"],
        [24, "24G"],
        [1000, "1kG"],
        [100000, "100kG"]
      ].map(([gbVal, lbl]) =>
        React.createElement(
          "text",
          {
            key: String(lbl),
            x: 20 + logFrac(Number(gbVal)) * barSpan,
            y: 108,
            textAnchor: "middle",
            fontSize: "8",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          String(lbl)
        )
      ),
      React.createElement(
        "text",
        {
          x: 20,
          y: 124,
          fontSize: "8.5",
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        `LBM=${budget.vramGbFp32.toFixed(1)} GB · Min 24GB y⁺=${Math.round(budget.minFeasibleYPlusAt24Gb)}`
      )
    )
  );
};

export const lab16FvmFdmLbm: LabDefinition<FvmFdmLbmSim> = {
  slug: "fvm-fdm-lbm-discretization",
  code: "1.6",
  pillarId: "pillar1",
  title: "FVM vs FDM Conservation & D2Q9 LBM",
  shortTitle: "FVM, FDM & LBM",
  subtitle:
    "Exact Gauss-divergence flux telescoping on skewed quads, live 48×24 D2Q9 BGK lattice Boltzmann, and the 3D uniform-grid y+ VRAM trap.",
  tags: ["Physics Theory", "Foundational", "2026 Frontier"],
  previewKind: "lbm",
  controlsSummary:
    "Switch between 4-cell FVM/FDM, Live D2Q9 LBM, and 3D VRAM/y+ Trap; drag vertices, cylinders, and lattice probes directly.",
  landmarkPapers: ["ferziger2020", "kruger2017lbm", "leveque2002", "cfo2025"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-conservation",
      kicker: "Conservation Numerics",
      title: "Discretizing Curved Air Without Creating or Deleting Mass",
      body: "Real airflow around an aircraft wing or turbine blade obeys strict conservation: fluid mass never vanishes or materializes out of thin air inside empty space. To simulate curved objects on a computer, engineers tile the surrounding air into discrete cells such as quadrilaterals in 2D or hexahedra in 3D. On screen right now are four quadrilateral cells meeting at one shifted interior vertex, with green arrows showing flow leaving a wall and orange arrows showing flow entering its neighbor.\n\nWhy does the choice of numerical method matter on a bent grid? **Finite Difference (FDM)** approximates derivatives along kinked grid lines point by point, so neighboring cells disagree slightly across curved faces and leak mass as a purely numerical artifact. **Finite Volume (FVM)** instead treats each cell like an airtight bank account, computing one shared **flux** (flow rate across a wall) per interior face so every bit leaving one cell enters its neighbor identically. Next, we add a live audit panel to compare their global mass errors.",
      callout: "Shared interior face fluxes (green out, orange in) balance identically across neighboring cells even when grid corners warp.",
      presetPatch: {
        mode: "fvm_fdm",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: ["fvm_mesh"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-fvm-audit",
      kicker: "Flux Telescoping",
      title: "4-Cell Flux Telescoping, Jacobian J, and Machine Zero",
      body: "Slide 1 contrasted point derivatives against cell-wall accounting on a warped four-cell patch. Now look at the labels `C0` through `C3` (net flux leaving each cell) and **Mean Skew** (how far cell angles bend away from a `90`-degree square), together with the new bottom audit cards. When **Finite Volume (FVM)** adds up all four cell balances, every shared interior wall appears twice with opposite signs ($F_{L\\to R} + F_{R\\to L} = 0$) and cancels in a chain called **flux telescoping**.\n\nOnly the outer boundary rim $\\partial\\Omega$ remains, holding FVM global conservation error below **machine zero** (`10⁻¹³` in 64-bit floating-point math). By contrast, **chain-rule FDM** maps warped cells into straight computational coordinates $(\\xi, \\eta)$ and weights each cell by its area **Jacobian** $J$, breaking exact pairwise cancellation so the numerical drift card climbs visibly. Next, we explore a completely different grid philosophy that skips warped cells altogether.",
      callout: "Compare the two audit cards below: FVM conservation stays at floating-point machine zero while chain-rule FDM drifts.",
      presetPatch: {
        mode: "fvm_fdm",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: ["fvm_mesh", "fvm_audit"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-d2q9",
      kicker: "Lattice Boltzmann",
      title: "Hopping Particle Populations on a D2Q9 Lattice",
      body: "Slides 1 and 2 warped quadrilateral meshes to hug curved bodies. **Lattice Boltzmann (LBM)** takes the opposite route: it keeps a perfectly regular square grid and replaces continuum PDE derivatives with **mesoscopic** particle packets, an intermediate view sitting between single colliding molecules and smooth macroscopic fluid fields. On screen now is a live 2D channel past a solid cylinder using the **D2Q9** stencil (`2` dimensions, `9` velocity links).\n\nEvery grid node stores nine particle populations $f_0$ through $f_8$: one resting bucket ($w_0 = 4/9$), four horizontal and vertical compass links ($w_{1..4} = 1/9$), and four diagonal links ($w_{5..8} = 1/36$). Those exact weights sum to `1` and ensure fourth-order rotational symmetry so drag never favors the square grid axes. Above, `viridis` (purple to yellow) shades quiet flow speed while alternating orange and blue patches highlight spinning wake vortices. Next, we see how local collisions set fluid viscosity.",
      callout: "Every timestep alternates local particle mixing inside each cell with exact neighbor hopping along the nine D2Q9 lattice arrows.",
      presetPatch: {
        mode: "lbm",
        tau: 0.58,
        uInlet: 0.105,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-bgk-lu",
      kicker: "BGK Collision",
      title: "Lattice Units, Relaxation τ, Viscosity, and Shear",
      body: "Slide 3 showed nine particle populations hopping across a square lattice each tick. Before hopping, every node executes a **BGK** (Bhatnagar-Gross-Krook) collision that gently nudges each population $f_q$ toward its local thermal balance, called the **equilibrium distribution** $f_q^{\\text{eq}}$, at a rate controlled by **relaxation time** $\\tau$. Everything is measured in dimensionless **lattice units** (`lu`) where cell spacing $\\Delta x = 1$ and timestep $\\Delta t = 1$, giving lattice sound speed squared $c_s^2 = 1/3$.\n\nKeeping inflow speed $u_0$ well below $c_s$ keeps the gas nearly incompressible, and kinetic theory links relaxation time straight to **kinematic viscosity** $\\nu = c_s^2(\\tau - 0.5) = (\\tau - 0.5)/3$. Pushing $\\tau$ at or below `0.5` produces zero or negative viscosity, a purely numerical instability that blows up the solver! Remarkably, the distance $\\|f - f^{\\text{eq}}\\|_2$ shown in the bottom stencil panel measures physical viscous shear stress directly, with zero extra derivative stencils. Next, we test how LBM handles solid walls.",
      callout: "Lower relaxation time lowers viscosity and sharpens shedding wakes, while the non-equilibrium gap spikes inside high-shear eddies.",
      presetPatch: {
        mode: "lbm",
        tau: 0.58,
        uInlet: 0.105,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: true,
      camera: { scale: 1.08, nx: 0.50, ny: 0.62 }
    },
    {
      id: "intro-5-poiseuille",
      kicker: "Wall Verification",
      title: "Halfway Bounce-Back and the Exact Poiseuille Parabola",
      body: "Slides 3 and 4 simulated an open cylinder wake, but before engineers trust any aerodynamic code on complex wings, they verify that solid walls enforce exact **no-slip** friction (fluid speed $u = 0$ at the wall). We now switch to a straight periodic channel with $N_y = 24$ rows, where solid wall cells sit on `row 0` and `row 23` and a uniform **Guo body force** $F_x$ pushes the fluid rightward like a steady pressure gradient.\n\nWhenever a hopping particle hits a solid cell, **halfway bounce-back** reverses it back along its incoming link. Because the particle travels half a cell to hit the boundary and half a cell back in one tick, zero velocity lands midway between solid and fluid nodes at $y = 0.5$ and $y = 22.5$. Watch the orange simulated velocity dots settle straight onto the white analytical **Poiseuille** parabola, proving zero hidden wall slip. Next, we check what happens when uniform LBM scales from 2D channels to real 3D aircraft.",
      callout: "Orange LBM velocity dots lining up with the white analytical Poiseuille parabola verify second-order no-slip wall accuracy.",
      presetPatch: {
        mode: "lbm",
        tau: 0.85,
        uInlet: 0.08,
        lbmChannel: "poiseuille",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-vram-trap",
      kicker: "3D Memory Scaling",
      title: "The 3D Uniform-Cube VRAM and y+ Wall-Unit Trap",
      body: "Slides 3 through 5 showed why uniform-grid LBM is wonderfully simple and fast in 2D. Yet in 3D external aerodynamics, uniform cubes collide with a brutal hardware wall. The 3D **D3Q19** lattice stores `19` velocity links (`1` rest, `6` face, `12` edge), consuming roughly `184` bytes per voxel across double buffers in GPU **VRAM** (video memory). Real wings carry razor-thin viscous boundary layers where engineers measure first-cell thickness in **dimensionless wall units** $y^+$ and need $y^+ \\le 1$ to capture drag accurately.\n\nBecause uniform cubes cannot flatten thin only perpendicular to the wing, halving spacing $\\Delta x$ multiplies 3D cell count and memory by $2^3 = 8\\times$. On screen, compare the overflowing red uniform-LBM bar against the `24 GB` GPU limit line (triggering an **OOM**, Out Of Memory crash while $y^+$ stays stuck above `300`) and the compact green **stretched FVM** bar that resolves $y^+ \\le 1$ inside about `1.1 GB`. Next, you start hands-on testing with warped FVM cells.",
      callout: "Halving uniform 3D cube size multiplies VRAM by eight, whereas stretched body-fitted FVM resolves thin wall layers compactly.",
      presetPatch: {
        mode: "vram_trap",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 2.2,
        reynoldsExp: 6.7
      },
      visibleLayers: ["vram_grid", "vram_meter"],
      focusHandles: [],
      hudIndices: [0, 1, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "fvm_fdm",
    tau: 0.62,
    uInlet: 0.095,
    lbmChannel: "cylinder",
    voxelMm: 1.8,
    reynoldsExp: 6.5
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Discretization Lab Mode",
      options: [
        { value: "fvm_fdm", label: "FVM vs FDM" },
        { value: "lbm", label: "D2Q9 LBM" },
        { value: "vram_trap", label: "3D VRAM Trap" }
      ]
    },
    {
      kind: "segment",
      key: "lbmChannel",
      label: "D2Q9 Domain",
      options: [
        { value: "cylinder", label: "Cylinder Wake" },
        { value: "poiseuille", label: "Poiseuille Channel" }
      ],
      visibleWhen: (p) => p.mode === "lbm"
    },
    {
      kind: "slider",
      key: "tau",
      label: "LBM Relaxation τ",
      min: 0.54,
      max: 1.3,
      step: 0.02,
      format: (v) => v.toFixed(2),
      visibleWhen: (p) => p.mode === "lbm"
    },
    {
      kind: "slider",
      key: "uInlet",
      label: "LBM Inflow Speed u₀",
      min: 0.03,
      max: 0.14,
      step: 0.005,
      format: (v) => `${v.toFixed(3)} lu`,
      visibleWhen: (p) => p.mode === "lbm"
    },
    {
      kind: "slider",
      key: "voxelMm",
      label: "3D Uniform Voxel Δx",
      min: 0.3,
      max: 5.5,
      step: 0.1,
      format: (v) => `${v.toFixed(1)} mm`,
      visibleWhen: (p) => p.mode === "vram_trap"
    },
    {
      kind: "slider",
      key: "reynoldsExp",
      label: "3D Reynolds (Re)",
      min: 5.2,
      max: 7.1,
      step: 0.1,
      format: (v) => `10^${v.toFixed(1)}`,
      visibleWhen: (p) => p.mode === "vram_trap"
    }
  ],
  presets: [
    {
      id: "skewed-fvm-conservation",
      label: "Skewed Quad FVM Proof",
      description: "Internal fluxes cancel to <1e-14 even on heavily skewed cells.",
      params: {
        mode: "fvm_fdm",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      }
    },
    {
      id: "d2q9-karman-vortex",
      label: "D2Q9 Kármán Vortex Wake",
      description: "Live 48×24 BGK collision + halfway bounce-back shedding.",
      params: {
        mode: "lbm",
        tau: 0.58,
        uInlet: 0.105,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      }
    },
    {
      id: "d2q9-poiseuille-parity",
      label: "D2Q9 Poiseuille Parabola",
      description: "Body-force channel converging to the exact analytical parabola.",
      params: {
        mode: "lbm",
        tau: 0.85,
        uInlet: 0.08,
        lbmChannel: "poiseuille",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      }
    },
    {
      id: "uniform-3d-vram-trap",
      label: "24 GB VRAM / y+ Trap",
      description: "Uniform 3D LBM hits 24 GB ceiling at y+ ≈ 300–560.",
      params: {
        mode: "vram_trap",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 2.2,
        reynoldsExp: 6.7
      }
    }
  ],
  steps: [
    {
      id: "fvm-telescoping",
      title: "Gauss Divergence & Exact Flux Telescoping",
      body:
        "Now let us stress-test the conservation audit from Slides 1 and 2 on a live four-cell mesh. Right now, the interior vertex sits slightly off center, creating only gentle skewness. Because **Finite Volume (FVM)** evaluates one shared flux $F_f$ on each interior wall (green leaving one cell, orange entering its neighbor), every interior pair cancels identically ($F_{L\\to R} + F_{R\\to L} = 0$), leaving only the outer boundary $\\partial\\Omega$.\n\nGrab the **Skew Vertex** handle and pull the interior corner far away from the middle to severely distort the four quadrilaterals. Watch the two readouts at the bottom as cell skewness climbs: verify that FVM conservation stays pinned at floating-point machine zero while **chain-rule FDM** builds a growing numerical mass drift.",
      tryPrompt:
        "Pull the Skew Vertex far off center to heavily distort the four cells, and compare how FVM Error stays at machine zero while FDM Drift climbs.",
      presetPatch: {
        mode: "fvm_fdm",
        lbmChannel: "cylinder",
        tau: 0.62,
        uInlet: 0.095,
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleControls: ["mode"],
      visibleLayers: ["fvm_mesh"],
      focusHandles: ["vertex"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.48 },
      goal: {
        prompt:
          "Severely warp the four-cell mesh using the interior vertex handle while verifying that FVM global conservation error stays at machine zero.",
        hint: "Drag the Skew Vertex handle much closer toward one of the outer corners or edges so the four quadrilaterals bend sharply away from 90-degree squares.",
        check: (sim, params) => {
          if (params.mode !== "fvm_fdm") return false;
          const res = evaluateFourCellFvmVsFdm(sim.vertexX, sim.vertexY);
          return res.meanSkewness >= 0.45 && res.fvmGlobalConservationError < 1e-13;
        },
        progressText: (sim) => {
          const res = evaluateFourCellFvmVsFdm(sim.vertexX, sim.vertexY);
          return `Mean Skew: ${Math.round(res.meanSkewness * 100)}% · FVM Err: ${res.fvmGlobalConservationError.toExponential(1)} · FDM Drift: ${res.fdmGlobalConservationError.toExponential(2)}`;
        }
      },
      whyExplanation:
        "You just proved discrete Gauss divergence conservation on a severely distorted grid. Even when corners bend sharply, every shared interior face computes one unique numerical flux, adding it to the receiving cell and subtracting the exact same number from its neighbor. That guarantees machine-zero global conservation, whereas non-conservative chain-rule finite differences lose pairwise cancellation and create artificial numerical sources.",
      takeaway:
        "Shared interior face fluxes cancel to machine precision in FVM regardless of cell skewness, whereas non-conservative FDM leaks mass.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\sum_{i}\\int_{\\Omega_i}\\nabla\\cdot\\mathbf{F}\\,dV = \\sum_{i}\\sum_{f\\in\\partial\\Omega_i} \\mathbf{F}_f\\cdot\\mathbf{n}_f A_f = \\sum_{f\\in\\partial\\Omega_{\\text{ext}}} F_f",
        note:
          "Gauss's divergence theorem guarantees exact pairwise cancellation $F_{L\\to R} + F_{R\\to L} = 0$ on every shared interior face, leaving only outer boundary fluxes.",
        citations: ["ferziger2020", "cfo2025", "leveque2002"]
      }
    },
    {
      id: "d2q9-bgk-weights",
      title: "D2Q9 Lattice Boltzmann & Exact Weights",
      bridgePages: [
        {
          id: "bridge-2a-d2q9-weights",
          kicker: "Concept Bridge",
          title: "From Warped Fluxes to 9 Lattice Weights (D2Q9)",
          body: "Step 1 proved that Finite Volume preserves mass even on heavily skewed quadrilaterals, at the cost of building and storing curved unstructured meshes. Now we switch to **D2Q9 Lattice Boltzmann (LBM)**, which keeps a perfectly regular square grid and tracks `9` mesoscopic particle populations $f_0$ through $f_8$ at every node.\n\nEach timestep alternates two simple operations: local collision inside every cell followed by exact neighbor streaming along the nine lattice links. The weights are not arbitrary: rest weight $w_0 = 4/9$, four compass weights $w_{1..4} = 1/9$, and four diagonal weights $w_{5..8} = 1/36$ sum to `1` and satisfy fourth-order rotational symmetry so drag never depends on how an obstacle aligns with the grid. Next, we inspect how collision rate sets viscosity.",
          callout: "Notice how 4/9 + 4(1/9) + 4(1/36) = 1 guarantees isotropic fluid inertia across all flow directions.",
          presetPatch: {
            mode: "lbm",
            lbmChannel: "cylinder",
            tau: 0.58,
            uInlet: 0.105,
            voxelMm: 1.8,
            reynoldsExp: 6.5
          },
          visibleLayers: ["lbm_field", "lbm_stencil"],
          focusHandles: [],
          hudIndices: [2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-2b-bgk-lu",
          kicker: "Concept Bridge",
          title: "BGK Relaxation τ, Lattice Viscosity ν, and Shear",
          body: "In the previous bridge, you saw the nine D2Q9 velocity links and their isotropic weights. During the collision half-step, the **BGK** rule relaxes every population $f_q$ toward its local equilibrium $f_q^{\\text{eq}}$ over relaxation timescale $\\tau$. Using dimensionless **lattice units** (`lu`) with spacing $\\Delta x = 1$ and step $\\Delta t = 1$, sound speed squared is $c_s^2 = 1/3$ and **kinematic viscosity** is $\\nu = c_s^2(\\tau - 0.5) = (\\tau - 0.5)/3$.\n\nKeeping $\\tau > 0.5$ prevents negative-viscosity numerical blowup. Look at the channel above: `viridis` colors smooth flow speed while bright orange and blue patches reveal alternating **Von Kármán** wake vortices where viscous shear stress $\\|f - f^{\\text{eq}}\\|_2$ spikes. Next, you will probe that live wake yourself.",
          callout: "Both the population Probe and the solid Cylinder obstacle can be dragged directly inside the live LBM channel.",
          presetPatch: {
            mode: "lbm",
            lbmChannel: "cylinder",
            tau: 0.58,
            uInlet: 0.105,
            voxelMm: 1.8,
            reynoldsExp: 6.5
          },
          visibleLayers: ["lbm_field", "lbm_stencil"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "We are now inside the live 2D **D2Q9** cylinder wake, where nine particle populations hop to neighboring grid nodes and relax toward equilibrium $f^{\\text{eq}}$ via BGK collision with viscosity $\\nu = (\\tau - 0.5)/3$. Behind the solid cylinder, alternating blue and orange patches show real physical **Von Kármán vortex shedding**, while the bottom stencil panel displays the nine streamed populations against their equilibrium targets.\n\nMove the **f₀..f₈ Probe** well away from its starting spot into a bright vortex core or quiet outer stream (or adjust relaxation time $\\tau$ or inflow speed $u_0$) to watch the non-equilibrium viscous shear stress $\\|f - f^{\\text{eq}}\\|_2$ respond, then answer the D2Q9 check.",
      tryPrompt:
        "Move the population Probe into a swirling wake vortex or outer stream (or shift relaxation time or inflow speed) to inspect non-equilibrium shear, then answer the check.",
      presetPatch: {
        mode: "lbm",
        lbmChannel: "cylinder",
        tau: 0.58,
        uInlet: 0.105,
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleControls: ["tau", "uInlet"],
      visibleLayers: ["lbm_field", "lbm_stencil"],
      focusHandles: ["lbmProbe", "cylinder"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Sample a different flow region with the population Probe (such as a swirling wake eddy or freestream) or adjust viscosity or inflow speed to inspect live BGK relaxation.",
        hint: "Drag the f0..f8 Probe handle several cells away from its starting spot into an orange or blue vortex core, or move the LBM Relaxation or Inflow Speed slider.",
        check: (sim, params) =>
          Math.hypot(sim.lbmProbeX - 22, sim.lbmProbeY - 12) >= 4 ||
          Math.abs(Number(params.tau ?? 0.58) - 0.58) >= 0.04 ||
          Math.abs(Number(params.uInlet ?? 0.105) - 0.105) >= 0.015,
        progressText: (sim) => {
          const probe = probeD2Q9Node(sim.lbm, sim.lbmProbeX, sim.lbmProbeY);
          const dist = Math.hypot(sim.lbmProbeX - 22, sim.lbmProbeY - 12);
          return `Probe (${probe.ix},${probe.iy}) · Shift=${dist.toFixed(1)} cells · ||f−f^eq||₂=${probe.nonEqNorm.toExponential(1)}`;
        }
      },
      microCheck: {
        question:
          "An engineer writing a 2D D2Q9 Lattice Boltzmann solver from scratch sets the rest weight $w_0 = 4/9$ and the four cardinal weights $w_{1..4} = 1/9$. Which diagonal weights $w_{5..8}$ and kinematic viscosity formula $\\nu$ guarantee fourth-order isotropy and exact Navier-Stokes recovery?",
        options: [
          "$w_{5..8} = 1/36$ and $\\nu = \\frac{1}{3}(\\tau - 0.5)$",
          "$w_{5..8} = 1/18$ and $\\nu = \\frac{1}{2}(\\tau - 0.5)$",
          "$w_{5..8} = 1/9$ and $\\nu = \\tau / 3$",
          "$w_{5..8} = 1/4$ and $\\nu = 0.5 - \\tau$"
        ],
        correctIndex: 0,
        hint: "All nine lattice weights must sum to `1`, and viscosity must vanish precisely when $\\tau$ reaches `0.5`.",
        explanation:
          "Subtracting $4/9 + 4(1/9) = 8/9$ from `1` leaves $1/9$ split across four diagonals, giving $w_{5..8} = 1/36$. Chapman-Enskog analysis then yields $c_s^2 = 1/3$ and $\\nu = c_s^2(\\tau - 0.5) = \\frac{1}{3}(\\tau - 0.5)$."
      },
      whyExplanation:
        "You just inspected macroscopic Navier-Stokes vortices emerging purely from local particle relaxation and neighbor hopping. Because the equilibrium part $f^{\\text{eq}}$ carries bulk density and velocity while the leftover departure $(f - f^{\\text{eq}})$ encodes viscous stress, regions of intense wake shear produce large non-equilibrium norms without finite-difference velocity gradients.",
      takeaway:
        "D2Q9 BGK collision and streaming recover viscous Navier-Stokes wakes using exact isotropic weights and local non-equilibrium shear.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "w_0 = \\frac{4}{9},\\; w_{1..4} = \\frac{1}{9},\\; w_{5..8} = \\frac{1}{36}, \\qquad c_s^2 = \\frac{1}{3}, \\qquad \\nu = c_s^2(\\tau - 0.5)",
        note:
          "Fourth-order Gauss-Hermite quadrature fixes the D2Q9 weights and produces exact Chapman-Enskog viscosity $\\nu = \\frac{1}{3}(\\tau - 0.5)$ in the low-Mach limit.",
        citations: ["kruger2017lbm"]
      }
    },
    {
      id: "poiseuille-validation",
      title: "Halfway Bounce-Back & Analytical Parity",
      bridgePages: [
        {
          id: "bridge-wake-to-poiseuille",
          kicker: "Concept Bridge",
          title: "Testing Solid Walls in a Periodic Poiseuille Channel",
          body: "Step 2 explored vortex shedding around a cylinder in open flow, but how do we know the solid wall rule enforces true zero-slip friction with no subtle numerical offset? We now remove the cylinder and switch to a clean benchmark: a straight periodic channel with $N_y = 24$ rows, solid walls on `row 0` and `row 23`, and uniform **Guo body forcing** $F_x$ acting like a constant pressure gradient.\n\nReversing particles that cross into solid cells (**halfway bounce-back**) places the effective zero-velocity wall `0.5` lattice units away from each solid node center, at $y = 0.5$ and $y = N_y - 1.5 = 22.5$. Next, you will compare the simulated velocity profile against the exact analytical parabola.",
          callout: "Orange simulated dots landing directly on the white analytical parabola verify exact halfway wall placement.",
          presetPatch: {
            mode: "lbm",
            lbmChannel: "poiseuille",
            tau: 0.85,
            uInlet: 0.08,
            voxelMm: 1.8,
            reynoldsExp: 6.5
          },
          visibleLayers: ["lbm_field", "lbm_stencil"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Before engineers trust any CFD code on aircraft wings, they validate wall friction on a flow with an exact textbook solution. In this $N_y = 24$-row channel, a uniform driving force $F_x$ balances viscous drag from kinematic viscosity $\\nu = (\\tau - 0.5)/3$, producing the exact **Poiseuille parabola** $u(y) = (F_x / 2\\nu)(y - y_{\\text{bot}})(y_{\\text{top}} - y)$ drawn in white.\n\nNotice how the orange LBM speed dots sit directly on that white curve all the way to both walls because **halfway bounce-back** reverses incoming particles mid-link. Adjust relaxation time $\\tau$ to change viscosity and peak channel speed, or drag the population probe close to the top or bottom wall, then answer the boundary-placement check.",
      tryPrompt:
        "Vary relaxation time to watch the orange LBM profile track the white analytical parabola, probe near a solid wall, and answer the bounce-back check.",
      presetPatch: {
        mode: "lbm",
        lbmChannel: "poiseuille",
        tau: 0.85,
        uInlet: 0.08,
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleControls: ["tau", "lbmChannel"],
      visibleLayers: ["lbm_field", "lbm_stencil"],
      focusHandles: ["lbmProbe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "You configure a straight D2Q9 Poiseuille channel with $N_y = 24$ rows (`row 0` and `row 23` marked solid) using halfway bounce-back, then compare against the analytical parabola $u(y)$. Where do the effective zero-velocity ($u = 0$) no-slip walls actually lie?",
        options: [
          "At $y = 0.0$ and $y = 23.0$, directly on the centers of the solid boundary nodes",
          "At $y = 1.0$ and $y = 22.0$, directly on the outermost fluid node centers",
          "Midway between solid and adjacent fluid nodes at $y = 0.5$ and $y = N_y - 1.5 = 22.5$",
          "At the channel centerline $y = 11.5$, where shear stress reaches zero"
        ],
        correctIndex: 2,
        hint: "Trace a single lattice tick: a particle travels half a cell from the fluid node to the wall link and half a cell back.",
        explanation:
          "Halfway bounce-back reflects outgoing populations mid-link, placing the zero-velocity wall exactly `0.5` lattice units from the solid node centers at $y_{\\text{bot}} = 0.5$ and $y_{\\text{top}} = N_y - 1.5 = 22.5$. Using full-grid coordinates $0$ and $23$ instead produces an apparent `1`-cell channel-width error."
      },
      whyExplanation:
        "You just verified a classic wall-boundary benchmark that catches subtle slip bugs before production runs. Because each reflected population spends half a timestep traveling to the wall link and half a timestep returning, the zero-velocity boundary sits halfway between solid and fluid nodes, giving second-order agreement with the analytical Poiseuille parabola.",
      takeaway:
        "Halfway bounce-back places the effective no-slip boundary midway between solid and fluid nodes, recovering exact second-order Poiseuille flow.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "u(y) = \\frac{F_x}{2\\nu}(y - y_{\\text{bot}})(y_{\\text{top}} - y), \\qquad y_{\\text{bot}} = 0.5,\\; y_{\\text{top}} = N_y - 1.5",
        note:
          "Under uniform Guo body forcing $F_x$, halfway bounce-back enforces second-order no-slip boundary accuracy on grid-aligned channels.",
        citations: ["kruger2017lbm"]
      }
    },
    {
      id: "uniform-vram-yplus",
      title: "The 3D Uniform-Grid VRAM & y+ Trap",
      bridgePages: [
        {
          id: "bridge-lbm-to-vram",
          kicker: "Concept Bridge",
          title: "Why Uniform 3D Cubes Hit a 24 GB GPU Wall Near Wings",
          body: "Steps 2 and 3 showcased why uniform Lattice Boltzmann is fast, local, and accurate on 2D channels. Now we scale up to a real 3D aircraft wing to see the honest engineering tradeoff between LBM and FVM. A 3D **D3Q19** lattice stores `19` velocity directions (about `184` bytes per voxel across double buffers) on uniform cubes that cannot flatten thin only perpendicular to the surface.\n\nHalving cube edge $\\Delta x$ therefore multiplies total cells and GPU memory by $2^3 = 8\\times$. Below, compare the uniform-LBM memory bar against the vertical black `24 GB` GPU limit line and the compact green **stretched FVM** bar (`4.5M` anisotropic cells achieving $y^+ \\le 1$ in about `1.1 GB`). Next, try shrinking the 3D cubes toward the thin boundary layer yourself.",
          callout: "The vertical black line marks a 24 GB GPU ceiling: uniform 3D LBM runs out of memory long before reaching y+ = 1.",
          presetPatch: {
            mode: "vram_trap",
            lbmChannel: "cylinder",
            tau: 0.62,
            uInlet: 0.095,
            voxelMm: 4.5,
            reynoldsExp: 6.7
          },
          visibleLayers: ["vram_grid", "vram_meter"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Around a high-speed 3D wing, skin friction lives inside a microscopic boundary layer where **dimensionless near-wall height** $y^+ = (\\Delta x / 2)\\,u_\\tau / \\nu$ (first-cell thickness measured in viscous wall units) should reach $y^+ \\le 1$. Right now, the uniform 3D **D3Q19** cubes start coarse enough to fit inside a `24 GB` GPU, yet $y^+$ sits in the hundreds, completely missing the viscous sublayer.\n\nUse the **Voxel Δx** handle or slider to refine the uniform cubic grid toward the wing surface until uniform 3D LBM smashes past the vertical black `24 GB` GPU memory wall. Notice how **stretched body-fitted FVM** avoids this cubic trap by flattening cells strictly normal to the wall while keeping wide spans along the wing.",
      tryPrompt:
        "Refine the uniform 3D voxel spacing toward the wall until uniform D3Q19 LBM overflows the 24 GB GPU limit while y+ still sits in the hundreds.",
      presetPatch: {
        mode: "vram_trap",
        lbmChannel: "cylinder",
        tau: 0.62,
        uInlet: 0.095,
        voxelMm: 5.0,
        reynoldsExp: 6.7
      },
      visibleControls: ["voxelMm", "reynoldsExp"],
      visibleLayers: ["vram_grid", "vram_meter"],
      focusHandles: ["voxelHeight"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt:
          "Shrink the uniform 3D lattice spacing toward the boundary layer until uniform D3Q19 LBM breaches the 24 GB GPU memory ceiling.",
        hint: "Drag the Voxel height handle downward (or lower the 3D Uniform Voxel spacing slider) until the red 3D LBM memory bar crosses well past the vertical 24 GB limit.",
        check: (sim, params) => getEffectiveVoxelMm(sim, params) <= 2.5,
        progressText: (sim, params) => {
          const vox = getEffectiveVoxelMm(sim, params);
          const reExp = clamp(Number(params.reynoldsExp ?? 6.7), 5.0, 7.2);
          const b = compute3DLbmVramBudget({ voxelSizeMm: vox, reynolds: Math.pow(10, reExp) });
          return `Δx=${vox.toFixed(2)} mm · VRAM=${b.vramGbFp32.toFixed(1)} GB (${b.fits24GbGpu ? "Fits 24 GB" : "OOM > 24 GB"}) · y⁺=${Math.round(b.yPlusUniform)}`;
        }
      },
      whyExplanation:
        "You just uncovered the core hardware-memory tradeoff separating uniform Cartesian LBM from anisotropic FVM. Because uniform cubes refine equally in all three directions, halving $\\Delta x$ inflates memory by $2^3 = 8\\times$, exhausting a `24 GB` GPU while $y^+$ still sits in the hundreds. Production 3D aerodynamics therefore pairs either stretched body-fitted FVM meshes or hierarchical octree-refined LBM with wall models.",
      takeaway:
        "Cubic uniform-grid memory scaling traps 24 GB 3D LBM at coarse wall units, whereas anisotropic stretched FVM resolves $y^+ \\le 1$ compactly.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\text{VRAM}_{\\text{D3Q19}} \\approx 184\\,\\text{B} \\times \\frac{V_{\\text{domain}}}{\\Delta x^3}, \\qquad y^+ = \\frac{(\\Delta x / 2)\\,u_\\tau}{\\nu}",
        note:
          "Halving uniform spacing $\\Delta x$ multiplies 3D memory by $8\\times$, whereas stretched FVM inflates thin prism layers strictly normal to the wing surface.",
        citations: ["kruger2017lbm", "leveque2002"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab16-q1-fvm-conservation",
      title: "Why Skewed FVM Keeps Exact Global Mass",
      question:
        "An aerodynamicist warps a four-cell mesh around a sharp wing leading edge until cells skew past `50%`, yet the Finite Volume solver's global mass conservation error stays below `10⁻¹³`. What guarantees this exact balance?",
      options: [
        "Finite Volume skips all cells whose corner angles deviate more than `45` degrees from a square.",
        "Every shared interior face evaluates one single flux added to the receiving cell and subtracted identically from its neighbor, canceling pairwise.",
        "Finite Volume automatically projects every warped quadrilateral back onto a uniform 1D line.",
        "Fluid velocity is forced to zero along every skewed interior edge to stop leaks."
      ],
      correctIndex: 1,
      hint: "Picture the green outward arrow and orange inward arrow crossing the exact same shared wall between two adjacent cells.",
      explanation:
        "By discrete Gauss divergence, summing cell balances sums fluxes over all faces. Computing one single flux $F_f$ on each shared interior wall guarantees $F_{L\\to R} + F_{R\\to L} = 0$ to floating-point machine precision regardless of skewness, leaving only outer boundary fluxes.",
      presetPatch: { mode: "fvm_fdm", tau: 0.62, uInlet: 0.095, lbmChannel: "cylinder", voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["fvm_mesh", "fvm_audit"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab16-q2-lbm-tau",
      title: "Stability Limit on BGK Relaxation τ",
      question:
        "While tuning a D2Q9 BGK cylinder wake to reach a higher Reynolds number, a student lowers relaxation time $\\tau$ to `0.48`. Using $\\nu = (\\tau - 0.5)/3$, what happens immediately and why?",
      options: [
        "The lattice switches smoothly into supersonic compressible shock-capturing mode.",
        "Halfway bounce-back shifts the solid wall ten cells deeper into the fluid domain.",
        "Kinematic viscosity $\\nu$ turns negative, acting like numerical anti-friction that amplifies oscillations into immediate blowup.",
        "The nine lattice weights rescale automatically to equal `1/9` in every direction."
      ],
      correctIndex: 2,
      hint: "Substitute $\\tau = 0.48$ into the Chapman-Enskog viscosity formula $\\nu = (\\tau - 0.5)/3$ and check its sign.",
      explanation:
        "Because $\\nu = c_s^2(\\tau - 0.5)$ with $c_s^2 = 1/3$, setting $\\tau \\le 0.5$ produces zero or negative kinematic viscosity. Instead of damping tiny perturbations, the BGK collision overshoots equilibrium and causes exponential numerical blowup.",
      presetPatch: { mode: "lbm", lbmChannel: "cylinder", tau: 0.56, uInlet: 0.105, voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      hudIndices: [2, 3]
    },
    {
      id: "lab16-q3-bounce-back-location",
      title: "Effective Wall Position in Halfway Bounce-Back",
      question:
        "In a grid-aligned D2Q9 channel validation test, solid wall cells sit on `row 0` and `row 23`. Where does halfway bounce-back enforce the effective zero-velocity ($u = 0$) wall?",
      options: [
        "Directly on top of the outermost fluid node centers at `y = 1.0` and `y = 22.0`.",
        "Three lattice cells inside the solid wall buffer.",
        "Along the exact channel centerline where velocity is highest.",
        "Midway (`0.5` lattice units) between solid boundary nodes and adjacent fluid nodes, at `y = 0.5` and `y = 22.5`."
      ],
      correctIndex: 3,
      hint: "Count the round-trip distance a particle travels leaving a fluid node, hitting the wall link, and returning in one timestep.",
      explanation:
        "In one lattice tick, a reflected particle travels `0.5` cell widths to the mid-link wall and `0.5` cell widths back to its starting fluid node. That places the zero-velocity wall at $y = 0.5$ and $y = N_y - 1.5$, giving second-order parity with the exact Poiseuille parabola.",
      presetPatch: { mode: "lbm", lbmChannel: "poiseuille", tau: 0.85, uInlet: 0.08, voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab16-q4-3d-vram-scaling",
      title: "3D Uniform Cubic Grid Scaling",
      question:
        "A uniform 3D D3Q19 LBM simulation around a car mirror uses `8 GB` of GPU VRAM at voxel edge $\\Delta x = 2.0\\text{ mm}$. To sharpen wake details, the team cuts uniform spacing in half to $\\Delta x = 1.0\\text{ mm}$. How much VRAM does the refined grid require?",
      options: [
        "`64 GB`, because halving uniform spacing across all three axes multiplies voxel count and memory by $2^3 = 8\\times$.",
        "`16 GB`, because halving cell width only doubles memory linearly.",
        "`32 GB`, because 3D grids scale quadratically like $\\Delta x^{-2}$.",
        "`8 GB`, because D3Q19 always keeps `19` velocity links per node."
      ],
      correctIndex: 0,
      hint: "Count how many `1 mm` cubes pack inside a single `2 mm` cube along length, width, and height.",
      explanation:
        "Refining a uniform 3D lattice by a factor of two doubles grid points along $x$, $y$, and $z$ simultaneously: $2 \\times 2 \\times 2 = 8\\times$ more voxels. Multiplying `8 GB` by `8` demands `64 GB`, immediately overflowing a `24 GB` GPU.",
      presetPatch: { mode: "vram_trap", tau: 0.62, uInlet: 0.095, lbmChannel: "cylinder", voxelMm: 1.2, reynoldsExp: 6.7 },
      visibleLayers: ["vram_grid", "vram_meter"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab16-q5-noneq-meaning",
      title: "What Non-Equilibrium Populations Encode",
      question:
        "When you drag the D2Q9 population probe from calm upstream air into the swirling cylinder wake, why does the non-equilibrium norm $\\|f - f^{\\text{eq}}\\|_2$ jump sharply upward?",
      options: [
        "Because Lattice Boltzmann stops conserving local mass inside turbulent wakes.",
        "Because steep velocity gradients and viscous shear stress inside vortices push particle populations away from local equilibrium.",
        "Because the lattice sound speed $c_s$ flips sign behind solid obstacles.",
        "Because the resting weight $w_0 = 4/9$ drops to zero wherever vorticity is nonzero."
      ],
      correctIndex: 1,
      hint: "Recall which physical stress tensor Chapman-Enskog theory connects to the departure $f^{\\text{neq}} = f - f^{\\text{eq}}$.",
      explanation:
        "Equilibrium populations $f^{\\text{eq}}$ encode local density and bulk velocity, while the non-equilibrium part $(f - f^{\\text{eq}})$ directly encodes the viscous shear-stress tensor. Strong velocity gradients in the wake therefore drive $\\|f - f^{\\text{eq}}\\|_2$ much higher than in calm freestream flow.",
      presetPatch: { mode: "lbm", lbmChannel: "cylinder", tau: 0.58, uInlet: 0.105, voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab16-intro-1",
      slideId: "intro-1-conservation",
      title: "Integral Conservation Laws vs Pointwise Differential Form",
      category: "theory",
      formula:
        "\\frac{d}{dt}\\int_{\\Omega_i} q\\,dV + \\oint_{\\partial\\Omega_i} \\mathbf{F}\\cdot\\mathbf{n}\\,dS = 0",
      markdown:
        "The differential PDE $\\partial_t q + \\nabla\\cdot\\mathbf{F} = 0$ assumes smooth derivatives, whereas the integral form over every control volume $\\Omega_i$ holds even across shocks and bent unstructured cells [@leveque2002]. Discretizing the integral form directly is the defining foundation of the Finite Volume Method (FVM) and modern conservative neural operators [@cfo2025].",
      citations: ["leveque2002", "cfo2025"]
    },
    {
      id: "dd-lab16-intro-2",
      slideId: "intro-2-fvm-audit",
      title: "Geometric Conservation Law & Chain-Rule FDM Metric Drift",
      category: "theory",
      formula:
        "\\frac{\\partial}{\\partial x} = \\frac{1}{J}\\left(y_\\eta\\frac{\\partial}{\\partial\\xi} - y_\\xi\\frac{\\partial}{\\partial\\eta}\\right), \\qquad \\sum_{f\\in\\text{int}} (F_{L\\to R} + F_{R\\to L}) = 0",
      markdown:
        "When non-conservative chain-rule FDM transforms derivatives onto curvilinear $(\\xi, \\eta)$ coordinates, discrete metric factors ($y_\\eta, y_\\xi$) fail to telescope across adjacent vertices unless special conservative metric identities are enforced [@ferziger2020]. FVM bypasses coordinate-mapping errors entirely because each shared face computes one flux used with opposite signs by its two neighboring cells.",
      citations: ["ferziger2020", "leveque2002"]
    },
    {
      id: "dd-lab16-intro-3",
      slideId: "intro-3-d2q9",
      title: "Gauss-Hermite Quadrature & Fourth-Order D2Q9 Isotropy",
      category: "theory",
      formula:
        "\\sum_{q=0}^8 w_q = 1, \\quad \\sum_{q=0}^8 w_q c_{q\\alpha} c_{q\\beta} = c_s^2 \\delta_{\\alpha\\beta}, \\quad \\sum_{q=0}^8 w_q c_{q\\alpha} c_{q\\beta} c_{q\\gamma} c_{q\\delta} = c_s^4(\\delta_{\\alpha\\beta}\\delta_{\\gamma\\delta} + \\delta_{\\alpha\\gamma}\\delta_{\\beta\\delta} + \\delta_{\\alpha\\delta}\\delta_{\\beta\\gamma})",
      markdown:
        "The D2Q9 weights ($w_0 = 4/9$, $w_{1..4} = 1/9$, $w_{5..8} = 1/36$) come from a tensor product of 3-point Gauss-Hermite quadrature rules [@kruger2017lbm]. Satisfying isotropic lattice moments up to fourth order guarantees that the viscous stress tensor in the recovered Navier-Stokes equations has zero directional grid bias.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-intro-4",
      slideId: "intro-4-bgk-lu",
      title: "BGK Collision Operator & Low-Mach Compressibility Error",
      category: "theory",
      formula:
        "f_q(\\mathbf{x}+\\mathbf{c}_q, t+1) = f_q(\\mathbf{x}, t) - \\frac{1}{\\tau}\\left(f_q - f_q^{\\text{eq}}\\right), \\qquad Ma = \\frac{|\\mathbf{u}|}{c_s} \\ll 1",
      markdown:
        "Standard single-relaxation BGK LBM recovers the weakly compressible Navier-Stokes equations with density fluctuations scaling as $\\mathcal{O}(Ma^2)$ [@kruger2017lbm]. Keeping lattice velocity $|\\mathbf{u}| \\lesssim 0.15\\text{ lu}$ ($Ma \\lesssim 0.26$) suppresses compressibility artifacts, while keeping $\\tau$ safely above `0.5` avoids over-relaxation instability.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-intro-5",
      slideId: "intro-5-poiseuille",
      title: "Guo Body Forcing & Elimination of Discrete Forcing Artifacts",
      category: "theory",
      formula:
        "S_q = \\left(1 - \\frac{1}{2\\tau}\\right) w_q \\left[\\frac{\\mathbf{c}_q - \\mathbf{u}}{c_s^2} + \\frac{(\\mathbf{c}_q\\cdot\\mathbf{u})\\mathbf{c}_q}{c_s^4}\\right]\\cdot\\mathbf{F}, \\qquad \\rho\\mathbf{u} = \\sum_q f_q\\mathbf{c}_q + \\frac{1}{2}\\mathbf{F}",
      markdown:
        "Naively adding a constant body force into $f_q$ injects spurious $\\mathcal{O}(\\Delta t)$ momentum errors into the continuity and stress equations [@kruger2017lbm]. Guo's forcing scheme introduces the $(1 - 1/(2\\tau))$ prefactor and half-step velocity shift, eliminating discrete forcing artifacts so Poiseuille flow matches the analytical parabola cleanly.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-intro-6",
      slideId: "intro-6-vram-trap",
      title: "D3Q19 Memory Footprint & Streaming Bandwidth Limits",
      category: "systems",
      formula:
        "\\text{Bytes/voxel} = 2 \\times 19 \\times 4\\text{ B} + \\text{aux} \\approx 184\\text{ B}, \\qquad N_{\\text{vox}} = \\frac{V_{\\text{domain}}}{\\Delta x^3}",
      markdown:
        "In 3D FP32 LBM, standard ping-pong double buffering of `19` populations plus solid flags and macroscopic fields consumes roughly `184` bytes per voxel (`~76` bytes with advanced in-place AA-pattern streaming) [@kruger2017lbm]. Even with memory compression, cubic $1/\\Delta x^3$ growth makes uniform-grid $y^+ \\le 1$ wing aerodynamics infeasible on single GPUs without octree refinement.",
      citations: ["kruger2017lbm", "ferziger2020"]
    },
    {
      id: "dd-lab16-step-1",
      slideId: "fvm-telescoping",
      title: "Discrete Gauss Conservation & Conservative Neural Fluxes",
      category: "theory",
      formula:
        "\\sum_{i}\\int_{\\Omega_i}\\nabla\\cdot\\mathbf{F}\\,dV = \\sum_{i}\\sum_{f\\in\\partial\\Omega_i} F_f = \\sum_{f\\in\\partial\\Omega_{\\text{ext}}} F_f",
      markdown:
        "Because every internal face $f$ is shared by cells $L$ and $R$ with opposite outward normals $\\mathbf{n}_L = -\\mathbf{n}_R$, evaluating one single-valued numerical flux $\\hat{\\mathbf{F}}_f$ guarantees $F_{L\\to R} + F_{R\\to L} = 0$ to `10⁻¹⁵` even on heavily skewed quads [@ferziger2020]. Conservative Flux Operators (`CFO`) embed this exact edge-antisymmetry directly into graph neural networks so learned PDE surrogates inherit exact conservation [@cfo2025].",
      citations: ["ferziger2020", "cfo2025"]
    },
    {
      id: "dd-lab16-bridge-2a",
      slideId: "bridge-2a-d2q9-weights",
      title: "Split Collide-Stream Parallelism on GPU Architectures",
      category: "systems",
      formula:
        "\\text{Collision (local): } f_q^*(\\mathbf{x}) = \\mathcal{C}(f(\\mathbf{x})), \\qquad \\text{Streaming (shift): } f_q(\\mathbf{x}+\\mathbf{c}_q) = f_q^*(\\mathbf{x})",
      markdown:
        "Unlike implicit FVM, which solves a global coupled linear system for pressure across the entire mesh at every step, explicit LBM decouples nonlinear physics into purely cell-local collisions and regular memory shifts [@kruger2017lbm]. That locality lets GPU LBM codes achieve billions of lattice-site updates per second on memory-bandwidth-bound hardware.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-bridge-2b",
      slideId: "bridge-2b-bgk-lu",
      title: "MRT & Regularized Collision Fixes Near Low Viscosity",
      category: "architecture",
      formula:
        "\\mathbf{f}^* = \\mathbf{f} - \\mathbf{M}^{-1}\\mathbf{S}\\mathbf{M}(\\mathbf{f} - \\mathbf{f}^{\\text{eq}})",
      markdown:
        "Single-relaxation BGK relaxes both physical shear modes and unphysical high-order ghost modes at the same rate $1/\\tau$, causing checkerboard instabilities as $\\tau \\to 0.5^+$ [@kruger2017lbm]. Multi-Relaxation-Time (`MRT`) and regularized LBM transform populations into moment space $\\mathbf{M}\\mathbf{f}$ so non-hydrodynamic modes damp rapidly while shear viscosity stays crisp.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-step-2",
      slideId: "d2q9-bgk-weights",
      title: "Chapman-Enskog Recovery of Viscous Stress From Non-Equilibrium",
      category: "theory",
      formula:
        "\\sigma_{\\alpha\\beta}^{\\text{visc}} = -\\left(1 - \\frac{1}{2\\tau}\\right)\\sum_{q=0}^8 c_{q\\alpha} c_{q\\beta}\\left(f_q - f_q^{\\text{eq}}\\right), \\qquad \\nu = \\frac{1}{3}\\left(\\tau - \\frac{1}{2}\\right)",
      markdown:
        "A multi-scale Chapman-Enskog expansion proves that the second velocity moment of the non-equilibrium population $f_q^{\\text{neq}} = f_q - f_q^{\\text{eq}}$ is directly proportional to the viscous strain-rate tensor $S_{\\alpha\\beta}$ [@kruger2017lbm]. Consequently, LBM computes local wall shear stress and Smagorinsky turbulence strain rates purely locally without finite-difference neighbor stencils.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-bridge-3",
      slideId: "bridge-wake-to-poiseuille",
      title: "Link-Wise Halfway Bounce-Back vs Wet-Node Boundaries",
      category: "architecture",
      formula:
        "f_{\\bar{q}}(\\mathbf{x}_f, t+1) = f_q^*(\\mathbf{x}_f, t), \\qquad y_{\\text{wall}} = y_s + \\frac{1}{2}\\Delta x",
      markdown:
        "Halfway bounce-back belongs to the family of link-wise wall schemes that require only flipping opposite lattice indices $\\bar{q}$ whenever a neighbor is marked solid [@kruger2017lbm]. It conserves mass exactly on arbitrary voxelized CAD geometries, though curved walls incur staircasing unless paired with interpolated Bouzidi bounce-back.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-step-3",
      slideId: "poiseuille-validation",
      title: "BGK Viscosity-Dependent Slip & Magic Parameter TRT",
      category: "theory",
      formula:
        "\\Lambda = \\left(\\tau^+ - \\frac{1}{2}\\right)\\left(\\tau^- - \\frac{1}{2}\\right) = \\frac{3}{16}",
      markdown:
        "Although halfway bounce-back is second-order accurate on straight channels, single-relaxation BGK introduces a subtle $\\mathcal{O}(\\tau^2)$ slip error when $\\tau$ grows far above `1.0` [@kruger2017lbm]. Two-Relaxation-Time (`TRT`) LBM splits symmetric and antisymmetric populations with two rates satisfying the magic parameter $\\Lambda = 3/16$, placing the exact Poiseuille wall at $y = 0.5$ independently of viscosity.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-bridge-4",
      slideId: "bridge-lbm-to-vram",
      title: "Anisotropic Prism Layers in Body-Fitted FVM",
      category: "systems",
      formula:
        "AR_{\\text{wall}} = \\frac{\\Delta x_{\\parallel}}{\\Delta y_{\\perp}} \\sim 10^2\\text{ to }10^3, \\qquad y^+ = \\frac{\\Delta y_1\\,u_\\tau}{2\\nu} \\le 1",
      markdown:
        "Because boundary-layer velocity gradients are hundreds of times steeper normal to a wing than along the chord, body-fitted FVM inflates razor-thin anisotropic prism layers with aspect ratios up to `1000:1` [@ferziger2020]. That directional stretching achieves $y^+ \\le 1$ across an entire aircraft wing in a few million cells (`~1.1 GB`), avoiding uniform-cube explosion.",
      citations: ["ferziger2020"]
    },
    {
      id: "dd-lab16-step-4",
      slideId: "uniform-vram-yplus",
      title: "Octree Refinement & Wall-Modeled LBM in Production Aero",
      category: "systems",
      formula:
        "\\text{VRAM}_{\\text{D3Q19}} \\approx 184\\,\\text{B} \\times \\frac{V_{\\text{domain}}}{\\Delta x^3}, \\qquad y^+ = \\frac{(\\Delta x / 2)\\,u_\\tau}{\\nu}",
      markdown:
        "At flight Reynolds numbers ($Re \\approx 5\\times 10^6$), resolving $y^+ \\le 1$ requires first-cell height $\\Delta y_1 \\sim 10\\,\\mu\\text{m}$. Uniform D3Q19 grids hit `24 GB` OOM around $y^+ \\approx 300\\text{ to }560+$ [@kruger2017lbm; @ferziger2020]. Industrial GPU LBM solvers bridge this gap with multi-level octree grid refinement near surfaces combined with equilibrium wall functions.",
      citations: ["ferziger2020", "kruger2017lbm"]
    }
  ],
  initSim: (params) => {
    const tau = clamp(Number(params.tau ?? 0.62), 0.53, 1.5);
    const uInlet = clamp(Number(params.uInlet ?? 0.095), 0.02, 0.15);
    const lbmChannel: D2Q9Mode =
      String(params.lbmChannel ?? "cylinder") === "poiseuille" ? "poiseuille" : "cylinder";
    const lbm = createD2Q9Sim({ nx: 48, ny: 24, tau, uInlet, mode: lbmChannel });
    stepD2Q9(lbm, lbmChannel === "poiseuille" ? 180 : 75);
    return {
      vertexX: 0.56,
      vertexY: 0.44,
      probeFaceIdx: 0,
      fvmShowAudit: true,
      lbm,
      lbmProbeX: 22,
      lbmProbeY: 12,
      voxelMmOverride: null,
      lastParamVoxelMm: Number(params.voxelMm ?? 1.8),
      lastTau: tau,
      lastUInlet: uInlet,
      lastLbmChannel: lbmChannel,
      phase: 0
    };
  },
  stepSim: (sim, dt, params) => {
    sim.phase = (sim.phase + dt) % 1000;
    syncLbmParams(sim, params);
    const mode = String(params.mode ?? "fvm_fdm") as Lab16Mode;
    if (mode === "lbm") {
      stepD2Q9(sim.lbm, 5);
    }
  },
  resetSim: (sim, params) => {
    sim.vertexX = 0.56;
    sim.vertexY = 0.44;
    sim.probeFaceIdx = 0;
    sim.lbmProbeX = 22;
    sim.lbmProbeY = 12;
    sim.voxelMmOverride = null;
    sim.lastParamVoxelMm = Number(params.voxelMm ?? 1.8);
    sim.lbm.cylX = 13.0;
    sim.lbm.cylY = 11.7;
    sim.lbm.mode =
      String(params.lbmChannel ?? "cylinder") === "poiseuille" ? "poiseuille" : "cylinder";
    sim.lbm.tau = clamp(Number(params.tau ?? 0.62), 0.53, 1.5);
    sim.lbm.uInlet = clamp(Number(params.uInlet ?? 0.095), 0.02, 0.15);
    sim.lastLbmChannel = sim.lbm.mode;
    sim.lastTau = sim.lbm.tau;
    sim.lastUInlet = sim.lbm.uInlet;
    rebuildD2Q9SolidMask(sim.lbm);
    resetD2Q9Fields(sim.lbm);
    stepD2Q9(sim.lbm, sim.lbm.mode === "poiseuille" ? 180 : 75);
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "fvm_fdm") as Lab16Mode;
    if (mode === "fvm_fdm") {
      const res = evaluateFourCellFvmVsFdm(sim.vertexX, sim.vertexY);
      return [
        {
          label: "FVM Error",
          value: res.fvmGlobalConservationError.toExponential(1),
          tone: "green"
        },
        {
          label: "FDM Drift",
          value: res.fdmGlobalConservationError.toExponential(2),
          tone: res.fdmGlobalConservationError > 1e-4 ? "red" : "blue"
        },
        {
          label: "Face Cancel",
          value: res.internalCancelResidual.toExponential(1),
          tone: "green"
        },
        {
          label: "Mean Skew",
          value: `${Math.round(res.meanSkewness * 100)}%`,
          tone: res.meanSkewness > 0.25 ? "orange" : "ink"
        }
      ];
    }

    if (mode === "lbm") {
      const probe = probeD2Q9Node(sim.lbm, sim.lbmProbeX, sim.lbmProbeY);
      const nu = D2Q9_CS2 * (sim.lbm.tau - 0.5);
      const reLbm = (sim.lbm.uInlet * (sim.lbm.cylR * 2)) / Math.max(1e-5, nu);
      return [
        {
          label: "Probe |u|",
          value: probe.speed.toFixed(4),
          unit: "lu",
          tone: "blue"
        },
        {
          label: "Lattice ρ",
          value: probe.rho.toFixed(4),
          tone: "ink"
        },
        {
          label: "Viscosity ν",
          value: nu.toFixed(4),
          tone: "purple"
        },
        {
          label: sim.lbm.mode === "cylinder" ? "Cylinder Re" : "LBM Steps",
          value: sim.lbm.mode === "cylinder" ? reLbm.toFixed(1) : `${sim.lbm.stepCount}`,
          tone: "orange"
        }
      ];
    }

    const reExp = clamp(Number(params.reynoldsExp ?? 6.5), 5.0, 7.2);
    const voxMm = getEffectiveVoxelMm(sim, params);
    const b = compute3DLbmVramBudget({
      voxelSizeMm: voxMm,
      reynolds: Math.pow(10, reExp)
    });
    return [
      {
        label: "Uniform y⁺",
        value: `${Math.round(b.yPlusUniform)}`,
        tone: b.yPlusUniform > 300 ? "red" : "amber"
      },
      {
        label: "3D LBM VRAM",
        value: `${b.vramGbFp32.toFixed(1)} GB`,
        tone: b.fits24GbGpu ? "amber" : "red"
      },
      {
        label: "Min 24GB y⁺",
        value: `${Math.round(b.minFeasibleYPlusAt24Gb)}`,
        tone: "red"
      },
      {
        label: "FVM (4.5M)",
        value: `${b.fvmVramGb.toFixed(2)} GB`,
        tone: "green"
      }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "fvm_fdm") as Lab16Mode;
    const outer = insetSafe(safe, 16);
    const showAudit = hasLayer(state, "fvm_audit");
    if (mode === "fvm_fdm") state.sim.fvmShowAudit = showAudit;
    const { topBox } = getLab16Panels(outer, mode, showAudit);
    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);

    if (mode === "fvm_fdm") {
      const sq = Math.min(topInner.w * 0.72, topInner.h * (showAudit ? 0.88 : 0.80));
      const ox = topInner.x + (topInner.w - sq) * 0.5;
      const oy = topInner.y + (topInner.h - sq) * (showAudit ? 0.52 : 0.44);

      const res = evaluateFourCellFvmVsFdm(state.sim.vertexX, state.sim.vertexY);
      const face = res.internalFaces[state.sim.probeFaceIdx % 4];
      const fmx = ox + 0.5 * (face.p1.x + face.p2.x) * sq;
      const fmy = oy + (1 - 0.5 * (face.p1.y + face.p2.y)) * sq;

      const handles: DragHandle[] = [
        {
          id: "vertex",
          x: ox + res.vertex.x * sq,
          y: oy + (1 - res.vertex.y) * sq,
          radius: 9,
          label: "Skew Vertex"
        },
        {
          id: "faceProbe",
          x: clamp(fmx, topInner.x + 12, topInner.x + topInner.w - 12),
          y: clamp(fmy, topInner.y + 12, topInner.y + topInner.h - 12),
          radius: 7,
          label: "Shared Face"
        }
      ];
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    if (mode === "lbm") {
      const cellW = topInner.w / state.sim.lbm.nx;
      const cellH = topInner.h / state.sim.lbm.ny;

      const handles: DragHandle[] = [
        {
          id: "lbmProbe",
          x: topInner.x + (state.sim.lbmProbeX + 0.5) * cellW,
          y: topInner.y + (state.sim.lbm.ny - 1 - state.sim.lbmProbeY + 0.5) * cellH,
          radius: 8,
          label: "f₀..f₈ Probe"
        }
      ];

      if (state.sim.lbm.mode === "cylinder") {
        handles.push({
          id: "cylinder",
          x: topInner.x + (state.sim.lbm.cylX + 0.5) * cellW,
          y: topInner.y + (state.sim.lbm.ny - 1 - state.sim.lbm.cylY + 0.5) * cellH,
          radius: 9,
          label: "Cylinder"
        });
      }
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    // vram_trap mode
    const wallY = topInner.y + topInner.h - 18;
    const voxMm = getEffectiveVoxelMm(state.sim, state.params);
    const t = clamp((voxMm - 0.2) / 5.8, 0, 1);
    const px = lerp(10, Math.max(24, topInner.h - 36), t);

    const handles: DragHandle[] = [
      {
        id: "voxelHeight",
        x: topInner.x + topInner.w * 0.3,
        y: wallY - px,
        radius: 9,
        label: "Voxel Δx"
      },
      {
        id: "wallGauge",
        x: topInner.x + topInner.w * 0.72,
        y: wallY - clamp(px * 0.5, 8, Math.max(12, topInner.h - 42)),
        radius: 7,
        label: "y+ Gauge"
      }
    ];
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);

    if (handleId === "vertex" || handleId === "faceProbe") {
      const showAudit = sim.fvmShowAudit;
      const { topBox } = getLab16Panels(outer, "fvm_fdm", showAudit);
      const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
      const sq = Math.min(topInner.w * 0.72, topInner.h * (showAudit ? 0.88 : 0.80));
      const ox = topInner.x + (topInner.w - sq) * 0.5;
      const oy = topInner.y + (topInner.h - sq) * (showAudit ? 0.52 : 0.44);
      if (handleId === "vertex") {
        sim.vertexX = clamp((ctx.x - ox) / sq, 0.18, 0.82);
        sim.vertexY = clamp(1 - (ctx.y - oy) / sq, 0.18, 0.82);
        return;
      }
      const fx = (ctx.x - ox) / sq;
      const fy = 1 - (ctx.y - oy) / sq;
      const dx = fx - sim.vertexX;
      const dy = fy - sim.vertexY;
      if (Math.abs(dy) >= Math.abs(dx)) {
        sim.probeFaceIdx = dy < 0 ? 0 : 2;
      } else {
        sim.probeFaceIdx = dx > 0 ? 1 : 3;
      }
      return;
    }

    if (handleId === "lbmProbe" || handleId === "cylinder") {
      const { topBox } = getLab16Panels(outer, "lbm", true);
      const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
      const ix = clamp(((ctx.x - topInner.x) / topInner.w) * sim.lbm.nx - 0.5, 2, sim.lbm.nx - 3);
      const iy = clamp(
        sim.lbm.ny - 1 - ((ctx.y - topInner.y) / topInner.h) * sim.lbm.ny + 0.5,
        2,
        sim.lbm.ny - 3
      );
      if (handleId === "lbmProbe") {
        sim.lbmProbeX = Math.round(ix);
        sim.lbmProbeY = Math.round(iy);
      } else {
        sim.lbm.cylX = clamp(ix, 7, 26);
        sim.lbm.cylY = clamp(iy, 6, sim.lbm.ny - 7);
        rebuildD2Q9SolidMask(sim.lbm);
      }
      return;
    }

    if (handleId === "voxelHeight" || handleId === "wallGauge") {
      const { topBox } = getLab16Panels(outer, "vram_trap", true);
      const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
      const wallY = topInner.y + topInner.h - 18;
      const maxPx = Math.max(24, topInner.h - 36);
      const dist = wallY - ctx.y;
      const t = clamp((dist - 10) / Math.max(1, maxPx - 10), 0, 1);
      sim.voxelMmOverride = 0.2 + t * 5.8;
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "fvm_fdm") as Lab16Mode;
    syncLbmParams(state.sim, state.params);
    const outer = insetSafe(safe, 16);
    const handles = lab16FvmFdmLbm.getHandles!(safe, state);

    // ========================================================================
    // MODE A: 4-Cell Skewed Quad FVM vs Non-Conservative FDM
    // ========================================================================
    if (mode === "fvm_fdm") {
      const showAudit = hasLayer(state, "fvm_audit");
      state.sim.fvmShowAudit = showAudit;
      const { topBox, botBox } = getLab16Panels(outer, "fvm_fdm", showAudit);

      const res = evaluateFourCellFvmVsFdm(state.sim.vertexX, state.sim.vertexY);
      const topInner = drawPanelFrame(
        ctx,
        topBox.x,
        topBox.y,
        topBox.w,
        topBox.h,
        "4-Cell Skewed Quad: FVM vs FDM",
        `Vertex=(${res.vertex.x.toFixed(2)}, ${res.vertex.y.toFixed(2)}) · Skew=${Math.round(res.meanSkewness * 100)}%`,
        PALETTE.green
      );

      const sq = Math.min(topInner.w * 0.72, topInner.h * (showAudit ? 0.88 : 0.80));
      const ox = topInner.x + (topInner.w - sq) * 0.5;
      const oy = topInner.y + (topInner.h - sq) * (showAudit ? 0.52 : 0.44);
      const toPx = (x: number, y: number): [number, number] => [ox + x * sq, oy + (1 - y) * sq];

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const topBounds = {
        x: topInner.x + 2,
        y: topInner.y + 2,
        w: Math.max(40, topInner.w - 4),
        h: Math.max(30, topInner.h - 4)
      };

      // Draw 4 quad cells shaded by skewness
      for (let c = 0; c < 4; c++) {
        const quad = res.cells[c];
        ctx.beginPath();
        quad.forEach((pt, i) => {
          const [px, py] = toPx(pt.x, pt.y);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        const sk = res.skewness[c];
        ctx.fillStyle =
          sk > 0.3
            ? `rgba(235, 104, 52, ${(0.08 + sk * 0.16).toFixed(2)})`
            : `rgba(42, 120, 214, ${(0.06 + sk * 0.12).toFixed(2)})`;
        ctx.fill();
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.6;
        ctx.stroke();

        const [cx, cy] = toPx(res.centroids[c].x, res.centroids[c].y);
        drawPillLabel(ctx, `C${c}: ${res.cellNetFluxFvm[c].toFixed(3)}`, cx, cy, {
          color: PALETTE.ink,
          border: PALETTE.line,
          font: topInner.w < 440 ? "600 8.5px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace",
          padX: topInner.w < 440 ? 4 : 6,
          padY: 2,
          bounds: topBounds
        });
      }

      // Draw opposing +F and -F flux arrows on all 4 internal shared faces
      res.internalFaces.forEach((face, idx) => {
        const [x1, y1] = toPx(face.p1.x, face.p1.y);
        const [x2, y2] = toPx(face.p2.x, face.p2.y);
        const mx = 0.5 * (x1 + x2);
        const my = 0.5 * (y1 + y2);
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy) || 1;
        // Normal in screen space
        const nx = dy / len;
        const ny = -dx / len;
        const arrowLen = clamp(Math.abs(face.fluxAtoB) * 32, 14, 34);
        const isSel = idx === state.sim.probeFaceIdx % 4;
        if (isSel) {
          ctx.save();
          ctx.strokeStyle = PALETTE.purple;
          ctx.lineWidth = 3.2;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.restore();
        }
        drawArrow(ctx, mx, my, mx + nx * arrowLen, my + ny * arrowLen, {
          color: PALETTE.green,
          lineWidth: 2,
          headLen: 6
        });
        drawArrow(ctx, mx, my, mx - nx * arrowLen, my - ny * arrowLen, {
          color: PALETTE.orange,
          lineWidth: 2,
          headLen: 6
        });
      });

      const activeFace = res.internalFaces[state.sim.probeFaceIdx % 4];
      drawPillLabel(
        ctx,
        `Face ${activeFace.cellA}↔${activeFace.cellB}: +F=${activeFace.fluxAtoB.toFixed(4)}  −F=${activeFace.fluxBtoA.toFixed(4)}`,
        topInner.cx,
        topInner.y + 12,
        {
          color: PALETTE.purple,
          border: `${PALETTE.purple}66`,
          maxWidth: topBounds.w,
          bounds: topBounds
        }
      );
      if (!showAudit) {
        drawPillRow(
          ctx,
          [
            {
              text: `FVM Error: ${res.fvmGlobalConservationError.toExponential(1)} (exact)`,
              color: PALETTE.green,
              border: `${PALETTE.green}66`
            },
            {
              text: `FDM Drift: ${res.fdmGlobalConservationError.toExponential(2)}`,
              color: res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue,
              border: `${res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue}66`
            }
          ],
          topInner.x + 8,
          topInner.y + topInner.h - (topInner.w < 430 ? 30 : 14),
          Math.max(60, topInner.w - 16),
          { align: "left", gapX: 6, rowH: 18 }
        );
      }
      ctx.restore();

      // Bottom summary panel comparing FVM vs FDM conservation residuals
      if (showAudit && botBox) {
        const botInner = drawPanelFrame(
          ctx,
          botBox.x,
          botBox.y,
          botBox.w,
          botBox.h,
          "Global Conservation Audit: ∑ Cells vs ∂Ω",
          `Boundary Flux ∫F·n ds = ${res.boundaryFluxTotal.toFixed(4)}`,
          PALETTE.blue
        );

        const stackCards = botInner.w < 460;
        if (stackCards) {
          const cardH = Math.max(32, (botInner.h - 8) * 0.5);
          const cw = botInner.w;
          const cy1 = botInner.y + 1;
          const cy2 = cy1 + cardH + 6;
          drawRoundedBox(ctx, botInner.x, cy1, cw, cardH, 8, {
            fill: "rgba(27, 175, 122, 0.08)",
            stroke: `${PALETTE.green}66`
          });
          drawRoundedBox(ctx, botInner.x, cy2, cw, cardH, 8, {
            fill:
              res.fdmGlobalConservationError > 1e-4
                ? "rgba(227, 73, 72, 0.09)"
                : "rgba(42, 120, 214, 0.07)",
            stroke:
              res.fdmGlobalConservationError > 1e-4 ? `${PALETTE.red}66` : `${PALETTE.blue}55`
          });

          ctx.save();
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          const mw = Math.max(80, cw - 20);
          const tightCard = cardH < 40;
          ctx.font = tightCard ? "700 9.5px Inter, sans-serif" : "700 10.5px Inter, sans-serif";
          ctx.fillStyle = PALETTE.green;
          ctx.fillText("Conservative FVM (Telescoping)", botInner.x + 10, cy1 + (tightCard ? 10 : 13), mw);
          ctx.font = tightCard ? "600 9px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(
            `∑ F_cell = ${res.fvmSumCellFluxes.toFixed(5)} · Err = ${res.fvmGlobalConservationError.toExponential(1)}`,
            botInner.x + 10,
            cy1 + (tightCard ? 24 : 29),
            mw
          );

          ctx.font = tightCard ? "700 9.5px Inter, sans-serif" : "700 10.5px Inter, sans-serif";
          ctx.fillStyle = res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue;
          ctx.fillText("Non-Conservative FDM (Chain-Rule)", botInner.x + 10, cy2 + (tightCard ? 10 : 13), mw);
          ctx.font = tightCard ? "600 9px ui-monospace, monospace" : "600 9.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(
            `∑ J·div = ${res.fdmSumCellIntegrals.toFixed(5)} · Drift = ${res.fdmGlobalConservationError.toExponential(1)}`,
            botInner.x + 10,
            cy2 + (tightCard ? 24 : 29),
            mw
          );
          ctx.restore();
        } else {
          const halfW = (botInner.w - 12) * 0.5;
          const mw = Math.max(80, halfW - 24);
          drawRoundedBox(ctx, botInner.x, botInner.y + 2, halfW, botInner.h - 4, 10, {
            fill: "rgba(27, 175, 122, 0.08)",
            stroke: `${PALETTE.green}66`
          });
          drawRoundedBox(ctx, botInner.x + halfW + 12, botInner.y + 2, halfW, botInner.h - 4, 10, {
            fill:
              res.fdmGlobalConservationError > 1e-4
                ? "rgba(227, 73, 72, 0.09)"
                : "rgba(42, 120, 214, 0.07)",
            stroke:
              res.fdmGlobalConservationError > 1e-4 ? `${PALETTE.red}66` : `${PALETTE.blue}55`
          });

          ctx.save();
          ctx.textBaseline = "middle";
          ctx.textAlign = "left";
          ctx.font = "700 11px Inter, sans-serif";
          ctx.fillStyle = PALETTE.green;
          ctx.fillText("Conservative FVM (Telescoping)", botInner.x + 12, botInner.y + 20, mw);
          ctx.font = "600 10.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(
            `∑ F_cell = ${res.fvmSumCellFluxes.toFixed(6)}`,
            botInner.x + 12,
            botInner.y + 40,
            mw
          );
          ctx.fillText(
            `Global Error = ${res.fvmGlobalConservationError.toExponential(2)}`,
            botInner.x + 12,
            botInner.y + 58,
            mw
          );

          const rx = botInner.x + halfW + 24;
          ctx.font = "700 11px Inter, sans-serif";
          ctx.fillStyle = res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue;
          ctx.fillText("Non-Conservative FDM (Chain-Rule)", rx, botInner.y + 20, mw);
          ctx.font = "600 10.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(`∑ J·div_FDM = ${res.fdmSumCellIntegrals.toFixed(6)}`, rx, botInner.y + 40, mw);
          ctx.fillText(
            `Global Drift = ${res.fdmGlobalConservationError.toExponential(2)}`,
            rx,
            botInner.y + 58,
            mw
          );
          ctx.restore();
        }
      }

      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "vertex" ? PALETTE.orange : PALETTE.purple,
          labelOffsetY: h.y < topInner.y + 34 ? 22 : -22,
          bounds: topInner
        });
      }
      return;
    }

    // ========================================================================
    // MODE B: Live 48x24 D2Q9 Lattice Boltzmann BGK Solver
    // ========================================================================
    if (mode === "lbm") {
      const { topBox, botBox } = getLab16Panels(outer, "lbm", true);
      const lbm = state.sim.lbm;

      const topInner = drawPanelFrame(
        ctx,
        topBox.x,
        topBox.y,
        topBox.w,
        topBox.h,
        `48×24 D2Q9 LBM: ${lbm.mode === "cylinder" ? "Cylinder Wake" : "Poiseuille Channel"}`,
        `Step ${lbm.stepCount} · τ=${lbm.tau.toFixed(2)} · ν=${(D2Q9_CS2 * (lbm.tau - 0.5)).toFixed(4)}`,
        PALETTE.blue
      );

      const cellW = topInner.w / lbm.nx;
      const cellH = topInner.h / lbm.ny;

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      // Render lattice cells: speed (viridis) or vorticity (diverging)
      const uScale = Math.max(0.04, lbm.uInlet * 1.45);
      for (let iy = 0; iy < lbm.ny; iy++) {
        for (let ix = 0; ix < lbm.nx; ix++) {
          const idx = iy * lbm.nx + ix;
          const x = topInner.x + ix * cellW;
          const y = topInner.y + (lbm.ny - 1 - iy) * cellH;
          if (lbm.solid[idx]) {
            ctx.fillStyle = PALETTE.slate;
          } else if (lbm.mode === "cylinder") {
            const vort = lbm.vorticity[idx];
            const spd = Math.hypot(lbm.ux[idx], lbm.uy[idx]);
            // Blend speed and signed vorticity for vivid wake eddies
            if (Math.abs(vort) > 0.008) {
              ctx.fillStyle = divergingColor(clamp(vort * 26, -1, 1), 0.85);
            } else {
              ctx.fillStyle = viridis(clamp(spd / uScale, 0, 1), 0.88);
            }
          } else {
            const spd = Math.hypot(lbm.ux[idx], lbm.uy[idx]);
            const maxP = Math.max(1e-4, (lbm.bodyForceX * Math.pow(lbm.ny - 2, 2)) / (8 * D2Q9_CS2 * (lbm.tau - 0.5)));
            ctx.fillStyle = viridis(clamp(spd / maxP, 0, 1), 0.88);
          }
          ctx.fillRect(x, y, cellW + 0.6, cellH + 0.6);
        }
      }

      // If Poiseuille mode, overlay analytical parabola on right side of channel
      if (lbm.mode === "poiseuille") {
        const nu = D2Q9_CS2 * (lbm.tau - 0.5);
        const yBot = 0.5;
        const yTop = lbm.ny - 1.5;
        const uMaxEx = Math.max(1e-5, (lbm.bodyForceX * Math.pow(yTop - yBot, 2)) / (8 * nu));
        const xBase = topInner.x + topInner.w * 0.62;
        const profW = topInner.w * 0.24;

        ctx.beginPath();
        for (let iy = 1; iy < lbm.ny - 1; iy++) {
          const uEx = (lbm.bodyForceX / (2 * nu)) * (iy - yBot) * (yTop - iy);
          const px = xBase + (uEx / uMaxEx) * profW;
          const py = topInner.y + (lbm.ny - 1 - iy + 0.5) * cellH;
          if (iy === 1) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = PALETTE.white;
        ctx.lineWidth = 2.6;
        ctx.stroke();

        // Numerical sample dots at mid-channel
        const midX = Math.floor(lbm.nx / 2);
        for (let iy = 1; iy < lbm.ny - 1; iy += 2) {
          const uNum = lbm.ux[iy * lbm.nx + midX];
          const px = xBase + clamp(uNum / uMaxEx, 0, 1.3) * profW;
          const py = topInner.y + (lbm.ny - 1 - iy + 0.5) * cellH;
          ctx.fillStyle = PALETTE.orange;
          ctx.beginPath();
          ctx.arc(px, py, 3, 0, Math.PI * 2);
          ctx.fill();
        }
        drawPillLabel(ctx, "White: Parabola · Dots: LBM", xBase, topInner.y + 14, {
          color: PALETTE.ink,
          border: PALETTE.line,
          bounds: { x: topInner.x + 2, y: topInner.y + 2, w: topInner.w - 4, h: topInner.h - 4 }
        });
      }

      ctx.restore();

      // Bottom panel: Live 9-population f0..f8 velocity star at draggable probe
      const probe = probeD2Q9Node(lbm, state.sim.lbmProbeX, state.sim.lbmProbeY);
      const lbmBot = botBox!;
      const botInner = drawPanelFrame(
        ctx,
        lbmBot.x,
        lbmBot.y,
        lbmBot.w,
        lbmBot.h,
        `9-Velocity D2Q9 Stencil @ (${probe.ix}, ${probe.iy})`,
        `ρ=${probe.rho.toFixed(4)} · u=(${probe.ux.toFixed(3)}, ${probe.uy.toFixed(3)})`,
        PALETTE.purple
      );

      const starR = clamp(Math.min(botInner.h * 0.34, botInner.w * 0.11), 15, 36);
      const starCx = botInner.x + starR * 1.45;
      const starCy = botInner.cy;

      for (let q = 1; q < 9; q++) {
        const lenScale = clamp(probe.f[q] / D2Q9_WEIGHTS[q], 0.4, 1.5);
        const tx = starCx + D2Q9_CX[q] * starR * lenScale;
        const ty = starCy - D2Q9_CY[q] * starR * lenScale;
        drawArrow(ctx, starCx, starCy, tx, ty, {
          color: q <= 4 ? PALETTE.blue : PALETTE.orange,
          lineWidth: 1.7,
          headLen: 5
        });
      }
      ctx.fillStyle = PALETTE.ink;
      ctx.beginPath();
      ctx.arc(starCx, starCy, clamp(probe.f[0] * 13, 3, 7), 0, Math.PI * 2);
      ctx.fill();

      // Right side text summary of exact weights + non-equilibrium norm
      const infoX = starCx + starR * 1.65;
      const infoW = Math.max(60, botInner.x + botInner.w - infoX - 6);
      const infoFont = botInner.w < 430 ? "600 9px ui-monospace, monospace" : "600 10px ui-monospace, monospace";
      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.font = infoFont;
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(
        `w₀=4/9 (${probe.f[0].toFixed(3)})  w₁₋₄=1/9  w₅₋₈=1/36`,
        infoX,
        botInner.y + botInner.h * 0.22,
        infoW
      );
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `c_s²=1/3 · ν=c_s²(τ−0.5)=${(D2Q9_CS2 * (lbm.tau - 0.5)).toFixed(4)}`,
        infoX,
        botInner.y + botInner.h * 0.52,
        infoW
      );
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText(
        `‖f−f^eq‖₂=${probe.nonEqNorm.toExponential(2)} (shear)`,
        infoX,
        botInner.y + botInner.h * 0.82,
        infoW
      );
      ctx.restore();

      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "cylinder" ? PALETTE.orange : PALETTE.purple,
          labelOffsetY: h.y < topInner.y + 34 ? 22 : -22,
          bounds: topInner
        });
      }
      return;
    }

    // ========================================================================
    // MODE C: 3D LBM Uniform Voxel VRAM & y+ Trap (Uniform 3D LBM vs Stretched FVM)
    // ========================================================================
    const { topBox, botBox } = getLab16Panels(outer, "vram_trap", true);

    const reExp = clamp(Number(state.params.reynoldsExp ?? 6.5), 5.0, 7.2);
    const voxMm = getEffectiveVoxelMm(state.sim, state.params);
    const budget = compute3DLbmVramBudget({
      voxelSizeMm: voxMm,
      reynolds: Math.pow(10, reExp)
    });

    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      "Uniform 3D LBM vs. Stretched FVM",
      `Δx=${voxMm.toFixed(2)}mm · Uniform y⁺=${Math.round(budget.yPlusUniform)}`,
      budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    const wallY = topInner.y + topInner.h - 18;
    const splitX = topInner.x + topInner.w * 0.5;
    const t = clamp((voxMm - 0.2) / 5.8, 0, 1);
    const voxPx = lerp(10, Math.max(24, topInner.h - 36), t);

    // Left half: Uniform Cartesian voxels
    const nCols = Math.ceil((splitX - topInner.x) / voxPx);
    const nRows = Math.ceil((wallY - topInner.y) / voxPx);
    ctx.strokeStyle = budget.fits24GbGpu ? "rgba(237, 161, 0, 0.45)" : "rgba(227, 73, 72, 0.5)";
    ctx.lineWidth = 1;
    for (let r = 0; r < nRows; r++) {
      const y = wallY - (r + 1) * voxPx;
      for (let c = 0; c < nCols; c++) {
        const x = topInner.x + c * voxPx;
        if (r === 0) {
          ctx.fillStyle = budget.fits24GbGpu
            ? "rgba(237, 161, 0, 0.16)"
            : "rgba(227, 73, 72, 0.16)";
          ctx.fillRect(x, y, voxPx, voxPx);
        }
        ctx.strokeRect(x, y, voxPx, voxPx);
      }
    }

    // Right half: Stretched FVM inflation layers (y+ <= 1)
    let curY = wallY;
    let stepH = 4;
    ctx.strokeStyle = "rgba(27, 175, 122, 0.55)";
    while (curY - stepH > topInner.y + 4) {
      curY -= stepH;
      ctx.beginPath();
      ctx.moveTo(splitX + 4, curY);
      ctx.lineTo(topInner.x + topInner.w, curY);
      ctx.stroke();
      stepH *= 1.38;
    }
    const fvmColW = (topInner.x + topInner.w - splitX) / 5;
    for (let c = 0; c <= 5; c++) {
      ctx.beginPath();
      ctx.moveTo(splitX + 4 + c * fvmColW, topInner.y + 4);
      ctx.lineTo(splitX + 4 + c * fvmColW, wallY);
      ctx.stroke();
    }

    // Divider & wall
    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(topInner.x, wallY, topInner.w, 18);
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(topInner.x, wallY);
    ctx.lineTo(topInner.x + topInner.w, wallY);
    ctx.stroke();

    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(splitX, topInner.y);
    ctx.lineTo(splitX, wallY);
    ctx.stroke();

    drawBadge(
      ctx,
      `Uniform LBM: y⁺=${Math.round(budget.yPlusUniform)}`,
      topInner.x + (splitX - topInner.x) * 0.5,
      topInner.y + 13,
      budget.fits24GbGpu ? PALETTE.amber : PALETTE.red,
      {
        maxWidth: Math.max(60, splitX - topInner.x - 10),
        bounds: { x: topInner.x + 2, y: topInner.y + 2, w: Math.max(40, splitX - topInner.x - 4), h: topInner.h - 4 }
      }
    );
    drawBadge(
      ctx,
      topInner.w < 380
        ? `FVM: y⁺=${budget.fvmYPlus.toFixed(2)}`
        : `Stretched FVM: y⁺=${budget.fvmYPlus.toFixed(2)}`,
      splitX + (topInner.x + topInner.w - splitX) * 0.5,
      topInner.y + 13,
      PALETTE.green,
      {
        maxWidth: Math.max(60, topInner.x + topInner.w - splitX - 10),
        bounds: { x: splitX + 2, y: topInner.y + 2, w: Math.max(40, topInner.x + topInner.w - splitX - 4), h: topInner.h - 4 }
      }
    );
    ctx.restore();

    // Bottom panel: 24 GB VRAM ceiling meter
    const vramBot = botBox!;
    const botInner = drawPanelFrame(
      ctx,
      vramBot.x,
      vramBot.y,
      vramBot.w,
      vramBot.h,
      "24 GB GPU Ceiling (D3Q19 = 184 B/vox)",
      `${(budget.nVoxelsTotal / 1e6).toFixed(1)}M voxels`,
      budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
    ctx.clip();

    const logMin = Math.log10(0.5);
    const logMax = Math.log10(200000);
    const logFrac = (gb: number) =>
      clamp((Math.log10(Math.max(0.5, gb)) - logMin) / (logMax - logMin), 0, 1);
    const barW = Math.max(40, botInner.w - 20);
    const capPx = logFrac(24) * barW;
    const usedPx = clamp(logFrac(budget.vramGbFp32) * barW, 4, barW);
    const fvmPx = clamp(logFrac(budget.fvmVramGb) * barW, 4, barW);

    const bar1Y = botInner.y + 13;
    const bar1H = clamp(botInner.h * 0.22, 12, 18);
    const bar2Y = bar1Y + bar1H + 5;
    const bar2H = clamp(botInner.h * 0.16, 10, 14);

    drawRoundedBox(ctx, botInner.x + 10, bar1Y, barW, bar1H, 6, {
      fill: PALETTE.soft,
      stroke: PALETTE.line
    });
    drawRoundedBox(ctx, botInner.x + 10, bar1Y, usedPx, bar1H, 6, {
      fill: budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
    });
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(botInner.x + 10 + capPx, bar1Y - 5);
    ctx.lineTo(botInner.x + 10 + capPx, bar1Y + bar1H + 5);
    ctx.stroke();

    ctx.font = "700 9px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("24 GB", clamp(botInner.x + 13 + capPx, botInner.x + 10, botInner.x + barW - 24), bar1Y - 8);

    drawRoundedBox(ctx, botInner.x + 10, bar2Y, fvmPx, bar2H, 5, {
      fill: PALETTE.green
    });

    const tickY = bar2Y + bar2H + 9;
    ctx.font = "500 8px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.sub;
    ctx.textBaseline = "middle";
    let lastTickX = -1e9;
    for (const [gbVal, lbl] of [
      [1, "1G"],
      [24, "24G"],
      [1000, "1kG"],
      [100000, "100kG"]
    ] as [number, string][]) {
      const tx = botInner.x + 10 + logFrac(gbVal) * barW;
      if (tx - lastTickX < 28) continue;
      ctx.textAlign = gbVal === 1 ? "left" : gbVal === 100000 ? "right" : "center";
      ctx.fillText(lbl, tx, tickY);
      lastTickX = tx;
    }

    const summaryY = Math.min(botInner.y + botInner.h - 7, tickY + 12);
    ctx.font = botInner.w < 420 ? "600 8.5px ui-monospace, monospace" : "600 10px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const summaryStr =
      botInner.w < 380
        ? `3D LBM ${budget.vramGbFp32.toFixed(0)}GB (${budget.fits24GbGpu ? "y+ blind" : "OOM>24GB"}) · 24GB → y⁺≥${Math.round(budget.minFeasibleYPlusAt24Gb)}`
        : `3D LBM = ${budget.vramGbFp32.toFixed(1)} GB (${budget.fits24GbGpu ? "y+ blind!" : "OOM > 24 GB!"}) · 24 GB forces y⁺ ≥ ${Math.round(budget.minFeasibleYPlusAt24Gb)}`;
    ctx.fillText(summaryStr, botInner.x + 10, summaryY, Math.max(60, botInner.w - 20));
    ctx.restore();

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: budget.fits24GbGpu ? PALETTE.amber : PALETTE.red,
        labelOffsetY: h.y < topInner.y + 34 ? 22 : -22,
        bounds: topInner
      });
    }
  },
  Inspector: Lab16Inspector
};
