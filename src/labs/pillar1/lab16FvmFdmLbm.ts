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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: FVM, FDM & LBM",
      body: "Real airflow around an aircraft wing or turbine blade obeys strict accounting: fluid mass never vanishes or appears out of thin air. In this lab, you will compare the three great ways engineers slice space to simulate fluids: curved **Finite Volume (FVM)** meshes, grid-based **Finite Difference (FDM)** derivatives, and particle-hopping **Lattice Boltzmann (LBM)** grids, and see where each shines or hits a wall.",
      callout: "Exact Gauss-divergence flux telescoping on skewed quads, live 48×24 D2Q9 BGK lattice Boltzmann, and the 3D uniform-grid y+ VRAM trap.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-conservation",
      kicker: "Conservation Numerics",
      title: "Discretizing Curved Air Without Creating or Deleting Mass",
      body: "In integral form, mass conservation says the rate of change inside any control volume $\\Omega_i$ equals the net **flux** crossing its walls: $\\frac{d}{dt}\\int_{\\Omega_i} q\\,dV + \\oint_{\\partial\\Omega_i} \\mathbf{F}\\cdot\\mathbf{n}\\,dS = 0$ (with conserved density $q$, flux vector $\\mathbf{F}$, and outward wall normal $\\mathbf{n}$). On screen right now are four warped quadrilateral cells meeting at one interior corner, with green arrows leaving a wall and orange arrows entering its neighbor.\n\nWhy does discretization choice matter on a bent grid? **Finite Difference (FDM)** estimates pointwise derivatives along curved grid lines, so neighboring cells disagree across warped walls and leak mass as a purely numerical artifact. **Finite Volume (FVM)** instead computes one shared flux $F_f$ per interior face, guaranteeing that every drop leaving one cell enters its neighbor identically. Next, we open a live audit panel to compare their global conservation errors.",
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
      body: "Slide 1 contrasted pointwise derivatives against integral face accounting on a warped four-cell patch. Now inspect cell labels `C0` through `C3` (net flux leaving each cell) and **Mean Skew** (how far corner angles bend from a `90`-degree square), paired with the new bottom audit cards.\n\nThink of four bank accounts transferring money only among themselves: every dollar debited from account A is credited to account B, so total cash across all four accounts never changes. **Finite Volume (FVM)** works the exact same way. When you sum all four cell balances, every shared interior wall appears twice with opposite signs ($F_{L\\to R} + F_{R\\to L} = 0$), canceling out in a chain called **flux telescoping**: $\\sum_i \\sum_{f \\in \\partial\\Omega_i} F_f = \\sum_{f \\in \\partial\\Omega_{\\text{ext}}} F_f$.\n\nOnly outer boundary fluxes along $\\partial\\Omega_{\\text{ext}}$ survive, pinning FVM global error below **machine zero** (`10⁻¹³` in 64-bit floating-point math). By contrast, **chain-rule FDM** maps warped cells onto straight coordinates $(\\xi, \\eta)$ weighted by area **Jacobian** $J$, breaking pairwise cancellation so its numerical drift grows visibly. Next, we try a completely different grid philosophy that skips warped cells altogether.",
      callout: "Compare the audit cards below: FVM conservation stays at floating-point machine zero while chain-rule FDM leaks numerically.",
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
      body: "Slides 1 and 2 warped quadrilateral meshes to hug curved bodies. **Lattice Boltzmann (LBM)** takes the opposite path: it keeps a perfectly regular square grid and tracks **mesoscopic** particle packets, a middle level between single molecules and smooth continuum fields. On screen now is a live 2D channel past a solid cylinder on the **D2Q9** lattice (`2` dimensions, `9` discrete velocity links $\\mathbf{c}_0$ through $\\mathbf{c}_8$).\n\nEach node stores nine populations $f_q$ that sum straight back to macroscopic density $\\rho = \\sum_{q=0}^8 f_q$ and momentum $\\rho\\mathbf{u} = \\sum_{q=0}^8 f_q\\mathbf{c}_q$. Its weights ($w_0 = 4/9$ at rest, $w_{1..4} = 1/9$ along compass axes, and $w_{5..8} = 1/36$ along diagonals) pass a quick gut check: $4/9 + 4(1/9) + 4(1/36) = 1$, enforcing fourth-order rotational symmetry so drag never biases along grid axes.\n\nAbove, `viridis` (purple to yellow) shades flow speed while alternating orange and blue patches reveal spinning wake vortices. Next, we see how local collisions control fluid viscosity.",
      callout: "Every step alternates cell-local particle relaxation with exact neighbor hopping along the nine D2Q9 velocity links.",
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
      body: "Slide 3 showed nine particle populations hopping across a square lattice each tick. Before hopping, every node executes a cell-local **BGK** (Bhatnagar-Gross-Krook) collision, $f_q(\\mathbf{x} + \\mathbf{c}_q, t+1) = f_q - \\frac{1}{\\tau}(f_q - f_q^{\\text{eq}})$, nudging each population toward local **equilibrium** $f_q^{\\text{eq}}$ over **relaxation time** $\\tau$. Everything uses dimensionless **lattice units** (`lu`) with spacing $\\Delta x = 1$ and step $\\Delta t = 1$, fixing lattice sound speed squared at $c_s^2 = 1/3$.\n\nKeeping inflow speed $u_0 \\ll c_s$ keeps the flow nearly incompressible, and kinetic theory links relaxation time straight to **kinematic viscosity**: $\\nu = c_s^2(\\tau - 0.5) = (\\tau - 0.5)/3$. Quick gut check: at $\\tau = 0.5$, viscosity hits zero, and pushing $\\tau < 0.5$ creates negative viscosity, a purely numerical instability that blows up the solver!\n\nRemarkably, the non-equilibrium gap $\\|f - f^{\\text{eq}}\\|_2$ in the bottom stencil panel measures physical viscous shear stress directly with zero neighbor derivatives. Next, we verify how LBM enforces solid walls.",
      callout: "Lower relaxation time $\\tau$ reduces viscosity and sharpens shedding wakes, while $\\|f - f^{\\text{eq}}\\|_2$ spikes inside high-shear eddies.",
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
      body: "Slides 3 and 4 simulated an open cylinder wake, yet before trusting any solver on curved wings, engineers verify exact **no-slip** wall friction ($u = 0$ at solid walls). We now switch to a straight periodic channel with $N_y = 24$ rows, solid wall cells on `row 0` and `row 23`, and a uniform **Guo body force** $F_x$ mimicking a steady pressure gradient. Its exact steady solution is the **Poiseuille parabola** $u(y) = \\frac{F_x}{2\\nu}(y - y_{\\text{bot}})(y_{\\text{top}} - y)$.\n\nHow does a square lattice enforce $u = 0$ without messy boundary equations? Whenever a streaming packet hits a solid node, **halfway bounce-back** simply sends it straight back along its incoming link. Because the packet travels half a cell to the wall link and half a cell back in one tick, zero velocity lands midway between solid and fluid nodes at $y_{\\text{bot}} = 0.5$ and $y_{\\text{top}} = 22.5$.\n\nWatch the orange simulated dots settle right onto the white analytical curve, confirming zero wall-slip error. Next, we see what happens when uniform LBM scales from 2D channels to 3D aircraft.",
      callout: "Orange LBM velocity dots aligning with the white analytical Poiseuille parabola verify second-order no-slip wall accuracy.",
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
      body: "Slides 3 through 5 showed why uniform-grid LBM is simple and fast in 2D. In 3D external aerodynamics, however, uniform cubes hit a brutal memory wall. A 3D **D3Q19** lattice stores `19` velocity links (`~184` bytes per voxel across double buffers in GPU **VRAM**, video memory), so total memory grows cubically as $\\text{VRAM} \\approx 184\\,\\text{B} \\times V_{\\text{domain}} / \\Delta x^3$.\n\nMeanwhile, capturing wing skin friction demands first-cell **dimensionless wall height** $y^+ = (\\Delta x / 2)\\,u_\\tau / \\nu \\le 1$ (using friction velocity $u_\\tau$). Quick gut check: because uniform cubes cannot flatten strictly perpendicular to the wing, cutting cube edge $\\Delta x$ in half multiplies 3D cell count and VRAM by $2^3 = 8\\times$!\n\nOn screen, compare the overflowing red uniform-LBM bar blasting past the `24 GB` GPU limit (an **OOM**, Out Of Memory failure while $y^+$ stays above `300`) against the compact green **stretched FVM** bar resolving $y^+ \\le 1$ inside `~1.1 GB`. Next, you test FVM conservation hands-on.",
      callout: "Halving uniform 3D cube edge $\\Delta x$ multiplies VRAM by $8\\times$, whereas stretched body-fitted FVM resolves thin wall layers compactly.",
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
        "Slides 1 and 2 contrasted Finite Volume face accounting against chain-rule Finite Difference mapping on a four-cell patch. At the starting interior vertex near center, cell skewness is mild and both global conservation metrics start small.\n\nSeeing both errors look modest on nearly square cells, an engineer claims that *any* discretization scheme leaks global mass once quadrilateral cells bend severely around a curved leading edge. Stress-test the four-cell mesh under extreme geometric skewness to test whether FVM and chain-rule FDM both suffer global conservation drift.",
      tryPrompt:
        "Falsify the universal-leak claim by driving the four-cell mesh into severe geometric skewness and comparing FVM against FDM global conservation error.",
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
          "Stress-test the four-cell patch under severe geometric skewness to separate exact flux telescoping from metric-mapping drift.",
        hint: "When the interior vertex warps cell corners far away from `90`-degree squares, why does adding one shared face flux $F_f$ to one neighbor and subtracting it from the other still cancel identically in FVM?",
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
        "You just refuted the universal-leak claim and verified discrete Gauss divergence conservation on a severely skewed mesh. Even under heavy distortion, FVM computes one unique flux $F_f$ per shared interior wall with opposite outward normals ($F_{L\\to R} + F_{R\\to L} = 0$), telescoping every interior contribution to floating-point machine zero (`< 10⁻¹³`). Chain-rule FDM lacks pairwise face cancellation across warped Jacobian weights and leaks mass numerically. Notice the honest tradeoff: FVM guarantees global conservation on bad grids, yet severe skewness still degrades local gradient accuracy and slows linear-solver convergence.",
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
          body: "Step 1 proved that Finite Volume preserves mass even on heavily skewed quadrilaterals, at the cost of constructing and storing curved unstructured meshes. Now we switch to **D2Q9 Lattice Boltzmann (LBM)**, which keeps a perfectly regular square grid and tracks `9` mesoscopic particle populations $f_0$ through $f_8$ at every node.\n\nEach timestep alternates two simple operations: local collision inside every cell followed by exact neighbor streaming along the nine lattice links. The weights are fixed by Gauss-Hermite quadrature: rest weight $w_0 = 4/9$, four compass weights $w_{1..4} = 1/9$, and four diagonal weights $w_{5..8} = 1/36$ sum to `1` and satisfy fourth-order rotational symmetry so drag never biases along grid axes. Next, we inspect how collision rate sets viscosity.",
          callout: "Notice how $4/9 + 4(1/9) + 4(1/36) = 1$ enforces isotropic fluid inertia across every flow direction.",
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
          body: "The previous bridge introduced the nine D2Q9 velocity links and isotropic weights. During the collision half-step, the **BGK** rule relaxes every population $f_q$ toward its local equilibrium $f_q^{\\text{eq}}$ over relaxation timescale $\\tau$. In dimensionless **lattice units** (`lu`) with spacing $\\Delta x = 1$ and step $\\Delta t = 1$, sound speed squared is $c_s^2 = 1/3$ and **kinematic viscosity** is $\\nu = c_s^2(\\tau - 0.5) = (\\tau - 0.5)/3$.\n\nKeeping $\\tau > 0.5$ prevents negative-viscosity numerical blowup. In the channel above, `viridis` shades flow speed while alternating orange and blue patches reveal real physical **Von Kármán** wake vortices where viscous shear stress $\\|f - f^{\\text{eq}}\\|_2$ concentrates. Next, you will probe that live wake directly.",
          callout: "Both the population Probe and the solid Cylinder obstacle can be moved directly inside the live LBM channel.",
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
        "We are now inside the live 2D **D2Q9** cylinder wake at relaxation time $\\tau = 0.58$ and inflow speed $u_0 = 0.105\\text{ lu}$, with alternating orange and blue **Von Kármán** eddies shedding downstream and the population probe resting in mid-wake.\n\nA colleague inspects the BGK collision rule and conjectures that once streaming runs, every fluid cell stays close to equilibrium so the non-equilibrium norm $\\|f - f^{\\text{eq}}\\|_2$ looks nearly uniform across calm upstream air and swirling wake vortices. Put that conjecture to the test across contrasting flow regions or viscosity regimes, then answer the D2Q9 check.",
      tryPrompt:
        "Falsify the uniform-equilibrium conjecture by sampling contrasting flow regions or varying viscosity/inflow speed, then answer the D2Q9 check.",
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
          "Sample a contrasting flow region or shift viscosity/inflow regime to test whether non-equilibrium shear $\\|f - f^{\\text{eq}}\\|_2$ stays uniform.",
        hint: "Which macroscopic physical tensor does Chapman-Enskog theory link to $(f - f^{\\text{eq}})$, and where around the cylinder are velocity gradients steepest versus flattest?",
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
          "An engineer coding a 2D D2Q9 solver sets $w_0 = 4/9$ and cardinal weights $w_{1..4} = 1/9$, then assigns diagonal weights $w_{5..8} = 1/18$ and viscosity $\\nu = \\tau / 3$. What two mathematical conditions do those choices violate?",
        options: [
          "The nine weights sum to `10/9` instead of `1` (true diagonals are $w_{5..8} = 1/36$), and omitting the `-0.5` discrete-streaming shift in $\\nu = \\frac{1}{3}(\\tau - 0.5)$ predicts wrong viscosity and misses the $\\tau = 0.5$ stability cliff.",
          "The weights sum to `1` correctly, but $c_s^2$ must equal `1/2` rather than `1/3` on a 9-link lattice.",
          "Diagonal weights must exceed cardinal weights ($w_{5..8} = 4/9$) because diagonal links are longer by $\\sqrt{2}$.",
          "Kinematic viscosity in BGK scales as $\\nu = 3(\\tau + 0.5)$, so $\\tau / 3$ underestimates viscosity by a factor of `9`."
        ],
        correctIndex: 0,
        hint: "Sum $w_0 + 4 w_{1..4} + 4 w_{5..8}$ and recall what happens to $\\nu = c_s^2(\\tau - 0.5)$ when $\\tau$ approaches `0.5`?",
        explanation:
          "Since $w_0 + 4 w_{1..4} = 4/9 + 4/9 = 8/9$, normalizing $\\sum w_q = 1$ leaves $1/9$ split over four diagonals, fixing $w_{5..8} = 1/36$ for fourth-order isotropy. Meanwhile, discrete streaming contributes $-c_s^2/2$ of numerical diffusivity, so Chapman-Enskog theory gives $\\nu = \\frac{1}{3}(\\tau - 0.5)$ with stability limit $\\tau > 0.5$."
      },
      whyExplanation:
        "You just refuted the uniform-equilibrium conjecture and saw Navier-Stokes shear emerge purely from cell-local kinetic departure. Equilibrium $f^{\\text{eq}}$ carries bulk density and momentum, while $(f - f^{\\text{eq}})$ encodes the viscous strain-rate tensor directly without finite-difference neighbor stencils, jumping sharply inside vortex cores and boundary shear layers. The engineering tradeoff: lowering $\\tau$ raises Reynolds number and sharpens vortices, yet approaching $\\tau \\to 0.5^+$ triggers single-relaxation BGK checkerboard instability.",
      takeaway:
        "D2Q9 BGK collision and streaming recover viscous Navier-Stokes wakes using exact isotropic weights and cell-local non-equilibrium shear.",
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
          body: "Step 2 explored vortex shedding around a cylinder in open flow, yet how do we verify that solid boundaries enforce exact zero-slip friction with no hidden offset? We now remove the cylinder and switch to a textbook benchmark: a straight periodic channel with $N_y = 24$ rows, solid wall cells on `row 0` and `row 23`, and uniform **Guo body forcing** $F_x$ acting as a steady pressure gradient.\n\nReversing populations that stream toward solid nodes (**halfway bounce-back**) enforces no-slip friction directly along wall links. Next, you will inspect the simulated velocity profile against the white analytical **Poiseuille** parabola and pinpoint where the zero-velocity wall actually lands.",
          callout: "Orange simulated dots landing on the white analytical parabola validate exact no-slip wall placement.",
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
        "In this $N_y = 24$-row periodic channel (`row 0` and `row 23` solid, $\\tau = 0.85$), uniform Guo forcing $F_x$ balances viscous drag from $\\nu = (\\tau - 0.5)/3$, producing the white analytical **Poiseuille parabola** $u(y) = \\frac{F_x}{2\\nu}(y - y_{\\text{bot}})(y_{\\text{top}} - y)$.\n\nA developer validating this code plugs the solid node centers ($y_{\\text{bot}} = 0.0, y_{\\text{top}} = 23.0$) into the analytical formula and finds a systematic velocity mismatch at every row. Probe near the solid boundaries and vary viscosity to see how tightly the orange dots track the exact parabola, then diagnose where halfway bounce-back actually places the $u = 0$ walls.",
      tryPrompt:
        "Inspect the near-wall rows and viscosity response against the analytical Poiseuille parabola, then diagnose where the true zero-velocity walls sit.",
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
          "In a $N_y = 24$-row D2Q9 Poiseuille channel (`row 0` and `row 23` solid) using halfway bounce-back, where do the effective zero-velocity ($u = 0$) walls actually lie, and what happens if you mistakenly compute the analytical parabola using channel height $H = 23$ instead of the true effective height?",
        options: [
          "The walls sit on the solid node centers (`0.0` and `23.0`), so $H = 23$ is exact.",
          "The walls sit on the outermost fluid node centers (`1.0` and `22.0`), so true height is $H = 21$.",
          "The walls sit midway between solid and fluid nodes at $y = 0.5$ and $y = 22.5$ ($H = 22$), so plugging $H = 23$ overpredicts centerline speed $u_{\\max} \\propto H^2$ by $(23/22)^2 - 1 \\approx 9.3\\%$.",
          "The wall position shifts linearly with viscosity $\\nu$, moving outward by $\\tau$ cells as relaxation time increases."
        ],
        correctIndex: 2,
        hint: "In one lattice tick, a reflected packet travels half a cell from the fluid node to the wall link and half a cell back; what effective channel width $H = y_{\\text{top}} - y_{\\text{bot}}$ does that leave?",
        explanation:
          "Halfway bounce-back reflects outgoing packets mid-link, placing the zero-velocity wall `0.5` lattice units from each solid node center at $y_{\\text{bot}} = 0.5$ and $y_{\\text{top}} = 22.5$ ($H = 22$). Because peak Poiseuille speed scales quadratically as $u_{\\max} = F_x H^2 / (8\\nu)$, mistakenly using $H = 23$ inflates the analytical prediction by $(23/22)^2 \\approx 1.093$ (`+9.3%`)."
      },
      whyExplanation:
        "You just diagnosed the classic half-cell wall offset that catches boundary bugs before production CFD runs. Each bounced population spends half a timestep traveling to the solid-fluid link midpoint and half a timestep returning, locating $u = 0$ at $y = 0.5$ and $y = N_y - 1.5$ with second-order accuracy. The engineering tradeoff: halfway bounce-back conserves mass effortlessly on voxelized CAD, yet curved surfaces suffer staircasing unless upgraded to interpolated bounce-back, and large $\\tau > 1$ introduces subtle $\\mathcal{O}(\\tau^2)$ slip under single-relaxation BGK.",
      takeaway:
        "Halfway bounce-back places the effective no-slip boundary midway between solid and fluid nodes, recovering second-order Poiseuille flow.",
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
          body: "Steps 2 and 3 showcased why uniform Lattice Boltzmann is fast, local, and accurate in 2D channels. Now we scale up to a real 3D aircraft wing to see the honest hardware tradeoff between uniform LBM and anisotropic FVM. A 3D **D3Q19** lattice stores `19` velocity links (`~184` bytes per voxel across double buffers) on uniform cubes that cannot flatten strictly normal to the wing.\n\nHalving cube edge $\\Delta x$ therefore multiplies total cells and GPU memory by $2^3 = 8\\times$. Below, compare the uniform-LBM memory bar against the vertical black `24 GB` GPU limit line and the compact green **stretched FVM** bar (`4.5M` anisotropic cells achieving $y^+ \\le 1$ in `~1.1 GB`). Next, test how far uniform refinement gets before hitting memory limits.",
          callout: "The vertical black line marks a `24 GB` GPU ceiling: compare how uniform 3D cubes and stretched FVM trade memory against $y^+$.",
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
        "Around a high-speed 3D wing ($Re = 10^{6.7}$), skin friction lives inside a razor-thin boundary layer where dimensionless first-cell height $y^+ = (\\Delta x / 2)\\,u_\\tau / \\nu$ should reach $y^+ \\le 1$. At the starting uniform spacing $\\Delta x = 5.0\\text{ mm}$, D3Q19 LBM fits comfortably inside a `24 GB` GPU, yet $y^+$ sits in the high hundreds.\n\nSeeing ample spare VRAM at `5.0 mm`, a junior engineer assumes cutting uniform voxel size $\\Delta x$ by a factor of two or more will easily resolve the viscous sublayer ($y^+ \\le 1$) on a single `24 GB` GPU. Test that assumption by refining toward the wing surface and checking what $y^+$ remains when uniform D3Q19 breaches the `24 GB` ceiling.",
      tryPrompt:
        "Falsify the single-GPU uniform-refinement assumption by refining the 3D cubes toward the boundary layer until uniform D3Q19 breaches the 24 GB VRAM ceiling.",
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
          "Falsify the single-GPU uniform-refinement claim by driving uniform D3Q19 LBM past the 24 GB VRAM ceiling and inspecting the remaining $y^+$.",
        hint: "In 3D, voxel count scales as $V_{\\text{domain}} / \\Delta x^3$; by what factor does VRAM multiply each time uniform cube edge $\\Delta x$ is halved, and where does $y^+$ still sit at `24 GB`?",
        check: (sim, params) => getEffectiveVoxelMm(sim, params) <= 2.5,
        progressText: (sim, params) => {
          const vox = getEffectiveVoxelMm(sim, params);
          const reExp = clamp(Number(params.reynoldsExp ?? 6.7), 5.0, 7.2);
          const b = compute3DLbmVramBudget({ voxelSizeMm: vox, reynolds: Math.pow(10, reExp) });
          return `Δx=${vox.toFixed(2)} mm · VRAM=${b.vramGbFp32.toFixed(1)} GB (${b.fits24GbGpu ? "Fits 24 GB" : "OOM > 24 GB"}) · y⁺=${Math.round(b.yPlusUniform)}`;
        }
      },
      whyExplanation:
        "You just refuted the single-GPU uniform-refinement assumption and uncovered the hardware wall separating uniform Cartesian LBM from anisotropic FVM. Because uniform cubes refine equally in all three axes, halving $\\Delta x$ multiplies memory by $2^3 = 8\\times$, exhausting `24 GB` while $y^+$ still sits in the hundreds. Production 3D aerodynamics resolves this tradeoff either with body-fitted stretched FVM prism layers (thin normal to the wall, wide along the chord, fitting in `~1.1 GB`) or with octree-refined GPU LBM paired with turbulent wall models.",
      takeaway:
        "Cubic $1/\\Delta x^3$ scaling traps uniform 24 GB 3D LBM at coarse wall units, whereas anisotropic stretched FVM resolves $y^+ \\le 1$ compactly.",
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
      title: "Global Conservation vs Local Accuracy on Skewed FVM",
      question:
        "An aerodynamicist warps a four-cell mesh around a sharp wing leading edge past `50%` skewness. A teammate claims that because FVM keeps global mass conservation error below `10⁻¹³`, skewness has zero downside for FVM accuracy. Which statement is actually correct?",
      options: [
        "FVM eliminates both global mass drift and local truncation error completely on skewed cells.",
        "Single-valued shared face fluxes guarantee exact pairwise cancellation ($F_{L\\to R} + F_{R\\to L} = 0$) to machine zero globally, even though severe skewness still degrades local face-gradient accuracy.",
        "Chain-rule FDM conserves global mass identically whenever every cell's area Jacobian $J$ stays positive.",
        "FVM maintains machine-zero conservation only on orthogonal Cartesian cells and leaks once skewness exceeds `45%`."
      ],
      correctIndex: 1,
      hint: "Separate global telescoping of shared interior face fluxes from local interpolation accuracy across non-orthogonal cell centers: which one stays exact regardless of skewness?",
      explanation:
        "Computing one shared flux $F_f$ per interior face guarantees $F_{L\\to R} + F_{R\\to L} = 0$ to floating-point machine zero globally on arbitrarily skewed cells. However, non-orthogonality between cell-center lines and face normals still adds local truncation error and requires skewness corrections in industrial FVM solvers.",
      presetPatch: { mode: "fvm_fdm", tau: 0.62, uInlet: 0.095, lbmChannel: "cylinder", voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["fvm_mesh", "fvm_audit"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab16-q2-lbm-tau",
      title: "Stability Cliff on BGK Relaxation τ",
      question:
        "To push a D2Q9 BGK cylinder wake to a higher Reynolds number without shrinking grid spacing, a student lowers relaxation time $\\tau$ from `0.58` to `0.48`. Using $\\nu = (\\tau - 0.5)/3$, what happens immediately and why?",
      options: [
        "Kinematic viscosity drops smoothly to $+0.0067\\text{ lu}$, producing crisp high-Reynolds turbulence.",
        "The BGK relaxation factor $1/\\tau$ drops below `1`, overdamping the wake back to laminar flow.",
        "Kinematic viscosity turns negative ($\\nu \\approx -0.0067\\text{ lu}$), making BGK over-relax past equilibrium ($1/\\tau > 2$) and amplify grid modes into immediate numerical blowup.",
        "The effective lattice sound speed $c_s$ doubles automatically to compensate for the smaller $\\tau$."
      ],
      correctIndex: 2,
      hint: "Substitute $\\tau = 0.48$ into both $\\nu = (\\tau - 0.5)/3$ and the BGK update $f^* = f - (1/\\tau)(f - f^{\\text{eq}})$; what happens when $1/\\tau > 2$?",
      explanation:
        "At $\\tau = 0.48$, $\\nu = (0.48 - 0.5)/3 \\approx -0.0067\\text{ lu}$ is strictly negative and $1/\\tau \\approx 2.08 > 2$. Each collision flips the sign of $(f - f^{\\text{eq}})$ with larger amplitude than before, acting like numerical anti-diffusion that causes exponential blowup.",
      presetPatch: { mode: "lbm", lbmChannel: "cylinder", tau: 0.56, uInlet: 0.105, voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      hudIndices: [2, 3]
    },
    {
      id: "lab16-q3-bounce-back-location",
      title: "Quantifying the Halfway Bounce-Back Channel Height",
      question:
        "You run a D2Q9 Poiseuille channel with $N_y = 24$ rows (`row 0` and `row 23` solid) using halfway bounce-back and uniform Guo forcing $F_x$. If you compare simulated centerline speed against $u_{\\max} = F_x H^2 / (8\\nu)$, which effective height $H$ matches the simulation to second order?",
      options: [
        "$H = 23.0\\text{ lu}$, measuring center-to-center between solid `row 0` and solid `row 23`.",
        "$H = 21.0\\text{ lu}$, measuring center-to-center between outermost fluid `row 1` and `row 22`.",
        "$H = 24.0\\text{ lu}$, equal to the total number of grid rows $N_y$.",
        "$H = 22.0\\text{ lu}$, because halfway bounce-back places the zero-velocity walls mid-link at $y = 0.5$ and $y = 22.5$."
      ],
      correctIndex: 3,
      hint: "If solid centers sit at `0` and `23` and halfway bounce-back places each $u = 0$ wall `0.5` lattice units inside the fluid gap, what is $y_{\\text{top}} - y_{\\text{bot}}$?",
      explanation:
        "Reflected populations travel `0.5` cell to the link midpoint and `0.5` cell back in one tick, placing $u = 0$ at $y_{\\text{bot}} = 0.5$ and $y_{\\text{top}} = N_y - 1.5 = 22.5$. The true hydraulic channel height is $H = 22.5 - 0.5 = 22.0\\text{ lu}$, giving exact second-order Poiseuille parity.",
      presetPatch: { mode: "lbm", lbmChannel: "poiseuille", tau: 0.85, uInlet: 0.08, voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      hudIndices: [0, 1]
    },
    {
      id: "lab16-q4-3d-vram-scaling",
      title: "3D Uniform Cubic Grid Scaling",
      question:
        "A uniform 3D D3Q19 LBM simulation around a side mirror uses `8 GB` of GPU VRAM at voxel edge $\\Delta x = 2.0\\text{ mm}$. To sharpen boundary-layer detail, the team cuts uniform spacing in half to $\\Delta x = 1.0\\text{ mm}$. How much VRAM does the refined uniform grid demand?",
      options: [
        "`64 GB`, because halving uniform spacing along all three axes multiplies voxel count and memory by $2^3 = 8\\times$.",
        "`16 GB`, because halving voxel width doubles memory linearly.",
        "`32 GB`, because surface-area refinement scales quadratically as $2^2 = 4\\times$.",
        "`128 GB`, because D3Q19 doubles both cell count ($8\\times$) and timestep count ($2\\times$) inside GPU memory."
      ],
      correctIndex: 0,
      hint: "How many `1 mm` cubes fill a single `2 mm` cube in 3D, and do extra explicit timesteps increase *memory* footprint or *runtime*?",
      explanation:
        "Halving uniform spacing doubles nodes along $x$, $y$, and $z$ simultaneously, multiplying voxel count and VRAM by $2^3 = 8\\times$ (`8 GB x 8 = 64 GB`). Note that halving $\\Delta x$ also doubles explicit timestep count (`16x` total compute), but extra timesteps extend wall-clock runtime rather than doubling instantaneous GPU VRAM.",
      presetPatch: { mode: "vram_trap", tau: 0.62, uInlet: 0.095, lbmChannel: "cylinder", voxelMm: 1.2, reynoldsExp: 6.7 },
      visibleLayers: ["vram_grid", "vram_meter"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab16-q5-noneq-meaning",
      title: "Non-Equilibrium Populations & Local Strain Rate",
      question:
        "Why can a D2Q9 Lattice Boltzmann solver compute local viscous shear stress (and even a Smagorinsky turbulence strain rate $|\\bar{S}|$) purely inside a single grid cell without finite-differencing neighbor velocities?",
      options: [
        "Because LBM assumes inviscid Euler flow where shear stress is identically zero everywhere.",
        "Because Chapman-Enskog expansion ties the second velocity moment of the local non-equilibrium departure $(f_q - f_q^{\\text{eq}})$ directly to the viscous strain-rate tensor $S_{\\alpha\\beta}$.",
        "Because macroscopic velocity $\\mathbf{u}$ is stored as a global polynomial across the entire channel.",
        "Because halfway bounce-back broadcasts wall shear stress instantaneously to every interior node."
      ],
      correctIndex: 1,
      hint: "In Chapman-Enskog theory, what macroscopic quantity does $f_q^{\\text{eq}}$ encode versus the second moment of $(f_q - f_q^{\\text{eq}})$?",
      explanation:
        "Equilibrium populations $f_q^{\\text{eq}}$ encode local $\\rho$ and $\\mathbf{u}$, whereas the non-equilibrium second moment $\\sum_q c_{q\\alpha} c_{q\\beta}(f_q - f_q^{\\text{eq}})$ is directly proportional to viscous stress $-2\\rho\\nu S_{\\alpha\\beta}$. That lets GPU LBM compute shear stress and subgrid eddy viscosity completely locally with zero neighbor reads.",
      presetPatch: { mode: "lbm", lbmChannel: "cylinder", tau: 0.58, uInlet: 0.105, voxelMm: 1.8, reynoldsExp: 6.5 },
      visibleLayers: ["lbm_field", "lbm_stencil"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab16-intro-1",
      slideIds: ["intro-0-overview", "intro-1-conservation"],
      title: "Integral Conservation Laws vs Pointwise Differential Form",
      category: "theory",
      formula:
        "\\frac{d}{dt}\\int_{\\Omega_i} q\\,dV + \\oint_{\\partial\\Omega_i} \\mathbf{F}\\cdot\\mathbf{n}\\,dS = 0",
      markdown:
        "Applying Gauss's divergence theorem to $\\partial_t q + \\nabla\\cdot\\mathbf{F} = 0$ converts pointwise spatial derivatives into a surface flux balance around control volume $\\Omega_i$ [@leveque2002]. Critically, the integral balance remains exact across shock discontinuities and arbitrarily distorted polyhedral cells where classical derivatives fail to exist. Modern Conservative Flux Operators (`CFO`) embed this exact edge-antisymmetric flux structure inside graph neural networks so learned CFD surrogates inherit machine-precision conservation [@cfo2025].",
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
        "In non-conservative curvilinear FDM, finite-differencing metric factors $(y_\\eta, y_\\xi, J)$ independently violates the discrete **Geometric Conservation Law (GCL)** $\\partial_\\xi(y_\\eta) - \\partial_\\eta(y_\\xi) = 0$, injecting spurious mass sources even in uniform freestream flow on skewed or moving grids [@ferziger2020]. FVM bypasses coordinate-transformation metrics completely by computing one shared flux $F_f$ per face, guaranteeing exact telescoping to $\\mathcal{O}(10^{-15})$ while focusing engineering effort on non-orthogonal gradient corrections [@leveque2002].",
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
        "Projecting the continuous Maxwell-Boltzmann equilibrium onto Hermite polynomials and integrating with a 2D tensor product of 3-point Gauss-Hermite nodes ($c_i \\in \\{-1, 0, 1\\}$, weights $1/6, 2/3, 1/6$) produces the exact D2Q9 weights $w_0 = 4/9$, $w_{1..4} = 1/9$, $w_{5..8} = 1/36$ [@kruger2017lbm]. Fourth-order tensor isotropy is essential: a simpler D2Q5 compass-only lattice fails the fourth-moment condition, causing directional viscosity bias along the `0°` and `45°` grid axes.",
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
        "Because D2Q9 truncates the Hermite expansion of $f_q^{\\text{eq}}$ at second order in $\\mathbf{u}$, isothermal BGK LBM recovers the weakly compressible Navier-Stokes equations with density fluctuations $\\delta\\rho/\\rho \\sim \\mathcal{O}(Ma^2)$ and cubic Galilean-invariance stress error $\\mathcal{O}(Ma^3)$ [@kruger2017lbm]. Keeping $|\\mathbf{u}| \\lesssim 0.15\\text{ lu}$ ($Ma \\lesssim 0.26$) suppresses both artifacts, whereas diffusive acoustic scaling ($\\Delta t \\propto \\Delta x^2$) keeps $Ma$ vanishingly small under grid refinement.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-intro-5",
      slideId: "intro-5-poiseuille",
      title: "Guo Body Forcing & Elimination of Discrete Lattice Artifacts",
      category: "theory",
      formula:
        "S_q = \\left(1 - \\frac{1}{2\\tau}\\right) w_q \\left[\\frac{\\mathbf{c}_q - \\mathbf{u}}{c_s^2} + \\frac{(\\mathbf{c}_q\\cdot\\mathbf{u})\\mathbf{c}_q}{c_s^4}\\right]\\cdot\\mathbf{F}, \\qquad \\rho\\mathbf{u} = \\sum_q f_q\\mathbf{c}_q + \\frac{1}{2}\\mathbf{F}",
      markdown:
        "Simply adding a body-force term directly into post-collision populations leaves $\\mathcal{O}(\\Delta t)$ cross-terms between $\\mathbf{F}$ and $\\nabla\\mathbf{u}$ in the Chapman-Enskog momentum balance, distorting Poiseuille profiles and creating spurious velocities near curved interfaces [@kruger2017lbm]. Guo's scheme splits the force symmetrically across pre- and post-collision steps via the $(1 - 1/(2\\tau))$ prefactor and half-step velocity shift $+\\frac{1}{2}\\mathbf{F}$, recovering second-order accuracy cleanly.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-intro-6",
      slideId: "intro-6-vram-trap",
      title: "D3Q19 Memory Footprint, AA-Pattern Streaming & Bandwidth Limits",
      category: "systems",
      formula:
        "\\text{Bytes/voxel} = 2 \\times 19 \\times 4\\text{ B} + \\text{aux} \\approx 184\\text{ B}, \\qquad N_{\\text{vox}} = \\frac{V_{\\text{domain}}}{\\Delta x^3}",
      markdown:
        "In 3D FP32 LBM, naive ping-pong double buffering of `19` populations plus solid flags and macroscopic caches uses `~184` bytes per voxel; in-place **AA-pattern** streaming cuts memory roughly in half (`~76` bytes/voxel in FP32, or `~38` bytes in FP16 storage with FP32 collision) [@kruger2017lbm]. Even with half-precision storage, cubic $1/\\Delta x^3$ growth still pushes a uniform $y^+ \\le 1$ full-wing domain past `10¹²` voxels (`> 30 TB`), proving why uniform Cartesian LBM cannot resolve high-Re wall sublayers without octree refinement [@ferziger2020].",
      citations: ["kruger2017lbm", "ferziger2020"]
    },
    {
      id: "dd-lab16-step-1",
      slideId: "fvm-telescoping",
      title: "Discrete Gauss Conservation, Non-Orthogonality & Neural Fluxes",
      category: "theory",
      formula:
        "\\sum_{i}\\int_{\\Omega_i}\\nabla\\cdot\\mathbf{F}\\,dV = \\sum_{i}\\sum_{f\\in\\partial\\Omega_i} F_f = \\sum_{f\\in\\partial\\Omega_{\\text{ext}}} F_f",
      markdown:
        "Because every internal face $f$ joins cells $L$ and $R$ with opposite outward normals $\\mathbf{n}_L = -\\mathbf{n}_R$, evaluating one single-valued numerical flux $\\hat{\\mathbf{F}}_f$ guarantees $F_{L\\to R} + F_{R\\to L} = 0$ to `10⁻¹⁵` even on badly skewed quads [@ferziger2020]. Note the distinction between conservation and consistency: extreme non-orthogonality still degrades diffusive face-gradient interpolation unless corrected explicitly. Conservative Flux Operators (`CFO`) wire this exact antisymmetric edge-flux sum into graph neural operators so learned surrogates conserve mass and momentum exactly [@cfo2025].",
      citations: ["ferziger2020", "cfo2025"]
    },
    {
      id: "dd-lab16-bridge-2a",
      slideId: "bridge-2a-d2q9-weights",
      title: "Split Collide-Stream Parallelism & Roofline Bandwidth",
      category: "systems",
      formula:
        "\\text{Collision (local): } f_q^*(\\mathbf{x}) = \\mathcal{C}(f(\\mathbf{x})), \\qquad \\text{Streaming (shift): } f_q(\\mathbf{x}+\\mathbf{c}_q) = f_q^*(\\mathbf{x})",
      markdown:
        "Implicit incompressible FVM must assemble and solve a global sparse Poisson system for pressure every timestep, creating global synchronization bottlenecks across GPUs. Explicit LBM avoids global elliptic solves altogether by splitting nonlinear relaxation into purely cell-local arithmetic followed by coalesced neighbor reads/writes [@kruger2017lbm]. Because arithmetic intensity is low (`~1-2 FLOP/byte`), GPU LBM performance is strictly memory-bandwidth-bound, routinely sustaining several billion lattice-site updates per second (GLUPS) on HBM3 accelerators.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-bridge-2b",
      slideId: "bridge-2b-bgk-lu",
      title: "MRT, Cumulant & Regularized Collisions Near Low Viscosity",
      category: "architecture",
      formula:
        "\\mathbf{f}^* = \\mathbf{f} - \\mathbf{M}^{-1}\\mathbf{S}\\mathbf{M}(\\mathbf{f} - \\mathbf{f}^{\\text{eq}})",
      markdown:
        "Single-relaxation BGK decays both physical shear-stress modes and unphysical high-order ghost moments (energy flux, kinetic energy squared) at the identical rate $1/\\tau$, causing odd-even checkerboard blowups whenever $\\tau \\to 0.5^+$ at high Reynolds numbers [@kruger2017lbm]. Multi-Relaxation-Time (`MRT`), regularized, and cumulant collision operators transform populations into moment space $\\mathbf{M}\\mathbf{f}$ so non-hydrodynamic ghost modes damp rapidly (`s_ghost ~ 1`) while physical shear viscosity remains arbitrarily small.",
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
        "Expanding $f_q = f_q^{(0)} + \\epsilon f_q^{(1)} + \\epsilon^2 f_q^{(2)}$ across acoustic ($t_1$) and diffusive ($t_2$) timescales proves that $f_q^{(1)} = -\\tau (\\partial_{t_1} + \\mathbf{c}_q\\cdot\\nabla_1) f_q^{\\text{eq}}$, whose second velocity moment is directly proportional to the viscous strain-rate tensor $S_{\\alpha\\beta}$ [@kruger2017lbm]. Consequently, LBM evaluates wall shear stress, drag, and Smagorinsky LES strain rates $|\\bar{S}|$ strictly locally inside each voxel with zero finite-difference neighbor stencils.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "dd-lab16-bridge-3",
      slideId: "bridge-wake-to-poiseuille",
      title: "Link-Wise Halfway Bounce-Back vs Interpolated Curved Walls",
      category: "architecture",
      formula:
        "f_{\\bar{q}}(\\mathbf{x}_f, t+1) = f_q^*(\\mathbf{x}_f, t), \\qquad y_{\\text{wall}} = y_s + \\frac{1}{2}\\Delta x",
      markdown:
        "Halfway bounce-back flips outgoing links $q \\to \\bar{q}$ whenever a neighbor voxel is solid, guaranteeing exact discrete mass conservation on arbitrarily complex voxelized CAD or porous-media scans [@kruger2017lbm]. Its subtle pathology appears on curved walls oblique to the grid: binary solid/fluid masks degrade geometry to first-order staircasing, so aerodynamic solvers use Bouzidi linear/quadratic interpolated bounce-back weighted by the exact sub-voxel link distance $q_{\\text{wall}} \\in (0, 1]$ to restore second-order surface drag.",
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
        "Although halfway bounce-back is second-order exact on straight channels at moderate $\\tau$, single-relaxation BGK introduces a numerical slip error proportional to $(\\tau - 0.5)^2 - 3/16$ that shifts the apparent wall inward whenever $\\tau$ rises well above `1.0` [@kruger2017lbm]. Two-Relaxation-Time (`TRT`) LBM splits symmetric ($f_q^+ = \\frac{1}{2}(f_q + f_{\\bar{q}})$) and antisymmetric ($f_q^-$) modes with independent rates locked to the magic parameter $\\Lambda = 3/16$, pinning the exact Poiseuille wall at $y = 0.5$ identically across all viscosities.",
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
        "Inside an attached aircraft boundary layer, wall-normal velocity gradients $\\partial u/\\partial y$ exceed streamwise gradients $\\partial u/\\partial x$ by two to three orders of magnitude [@ferziger2020]. Body-fitted FVM exploits this anisotropy by extruding thin prism/hexahedral layers with aspect ratios up to `1000:1`, achieving $y^+ \\le 1$ across an entire 3D wing in a few million cells (`~1.1 GB`). The tradeoff is stiffer algebraic coupling across high-aspect-ratio cells, requiring implicit multigrid or line-relaxation linear solvers instead of simple explicit stepping.",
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
        "At flight Reynolds numbers ($Re \\approx 5\\times 10^6$), resolving $y^+ \\le 1$ requires first-cell height $\\Delta y_1 \\sim 10\\,\\mu\\text{m}$, forcing uniform D3Q19 grids into `24 GB` OOM around $y^+ \\approx 300\\text{ to }560+$ [@kruger2017lbm; @ferziger2020]. Industrial GPU LBM solvers bridge this gap with multi-level octree refinement (halving $\\Delta x$ and $\\Delta t$ locally around surfaces under acoustic scaling while rescaling non-equilibrium populations across coarse-fine interfaces) paired with algebraic wall functions for $y^+ \\sim 30\\text{ to }150$.",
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
