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
    const fvmLog = Math.log10(Math.max(1e-16, res.fvmGlobalConservationError));
    const fdmLog = Math.log10(Math.max(1e-16, res.fdmGlobalConservationError));
    const barW = (valLog: number) => clamp(((valLog + 16) / 16) * barMaxW, 3, barMaxW);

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
          width: barW(fvmLog),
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
          width: barW(fdmLog),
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
    const H = 132;
    const maxF = Math.max(0.5, ...probe.f, ...probe.fEq);
    const bw = (W - 24) / 9;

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
        probe.f.map((fq, q) => {
          const x = 12 + q * bw;
          const hF = (clamp(fq, 0, maxF) / maxF) * 82;
          const hEq = (clamp(probe.fEq[q], 0, maxF) / maxF) * 82;
          const baseY = 104;
          return React.createElement(
            "g",
            { key: q },
            React.createElement("rect", {
              x: x + 2,
              y: baseY - hF,
              width: bw * 0.44,
              height: hF,
              rx: 2,
              fill: PALETTE.blue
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
            x: 12,
            y: 128,
            fontSize: "8.2",
            fill: PALETTE.blue,
            fontFamily: "ui-monospace, monospace"
          },
          "■ f_q (streamed)"
        ),
        React.createElement(
          "text",
          {
            x: 132,
            y: 128,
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
  const H = 122;
  const maxGb = Math.max(40, budget.vramGbFp32 * 1.1);
  const capX = 20 + (24 / maxGb) * 224;
  const lbmW = clamp((budget.vramGbFp32 / maxGb) * 224, 4, 228);
  const fvmW = clamp((budget.fvmVramGb / maxGb) * 224, 4, 228);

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
          y: 74,
          fontSize: "9",
          fill: PALETTE.ink,
          fontFamily: "ui-monospace, monospace"
        },
        `Stretched FVM (4.5M cells · y⁺=${budget.fvmYPlus.toFixed(2)})`
      ),
      React.createElement("rect", {
        x: 20,
        y: 80,
        width: fvmW,
        height: 15,
        rx: 4,
        fill: PALETTE.green
      }),
      React.createElement(
        "text",
        {
          x: 20,
          y: 112,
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
      id: "intro-1-hook",
      kicker: "Numerical Fluid Dynamics",
      title: "How Grids & Particle Lattices Keep Mass Exact",
      body: "When CFD solvers run on bent body-fitted meshes or uniform GPU voxel grids, tiny discretization mismatches can slowly invent or destroy fluid over thousands of time steps. Finite Volume meshes and Lattice Boltzmann collisions preserve exact local conservation, yet uniform 3D grids hit a massive GPU memory wall near wings.",
      callout: "Opposing green and orange arrows on shared faces cancel out identically so zero mass leaks.",
      presetPatch: {
        mode: "fvm_fdm",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: ["fvm_audit"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-visual",
      kicker: "Visual Guide",
      title: "Live Particle Streams & Vortex Wakes",
      body: "In the live Lattice Boltzmann channel, fluid emerges from particle populations hopping across nine grid directions at every cell. Blue and orange eddies peel off behind the obstacle while the bottom velocity star shows how strongly particles stream along each lattice link.",
      callout: "Blue and orange eddies mark alternating vorticity shed behind the solid cylinder.",
      presetPatch: {
        mode: "lbm",
        tau: 0.58,
        uInlet: 0.105,
        lbmChannel: "cylinder",
        voxelMm: 1.8,
        reynoldsExp: 6.5
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [3],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-tool",
      kicker: "Your Tool",
      title: "Skewed Cells, Wall Bounce & the 24 GB Trap",
      body: "Next you will warp a quad mesh until Finite Difference drifts while Finite Volume stays exact, probe nine-direction particle shear in a wake, verify Poiseuille wall parity, and shrink 3D voxels until a 24 GB GPU runs out of memory.",
      callout: "Uniform 3D cubes multiply GPU memory by eight every time you halve cell height near a wall.",
      presetPatch: {
        mode: "vram_trap",
        tau: 0.62,
        uInlet: 0.095,
        lbmChannel: "cylinder",
        voxelMm: 2.2,
        reynoldsExp: 6.7
      },
      visibleLayers: [],
      focusHandles: [],
      hudIndices: [1],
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
      id: "xlb-24gb-trap",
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
        "Starting on a 4-cell mesh, let's compare how Finite Volume (FVM) and Finite Difference (FDM) grids conserve mass. Because every shared interior face pairs equal green and orange arrows pointing opposite ways, internal errors telescope and cancel out completely. Drag the Skew Vertex handle off-center to warp the cells while FVM error stays near machine zero.",
      tryPrompt:
        "Drag the **Skew Vertex** far off-center until Mean Skew ≥ 45% and watch FVM error stay `< 1e-13` while chain-rule FDM drifts.",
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
          "Drag the **Skew Vertex** off-center until Mean Skew ≥ 45% while FVM Error stays < 1e-13.",
        check: (sim, params) => {
          if (params.mode !== "fvm_fdm") return false;
          const res = evaluateFourCellFvmVsFdm(sim.vertexX, sim.vertexY);
          return res.meanSkewness >= 0.45 && res.fvmGlobalConservationError < 1e-13;
        },
        progressText: (sim) => {
          const res = evaluateFourCellFvmVsFdm(sim.vertexX, sim.vertexY);
          return `Skew: ${Math.round(res.meanSkewness * 100)}% (target ≥ 45%) · FVM Err: ${res.fvmGlobalConservationError.toExponential(1)}`;
        }
      },
      whyExplanation:
        "Even when the center vertex warps the four cells into skewed quadrilaterals, every shared interior face computes one flux value, adding it to one cell and subtracting it from its neighbor. Those internal face fluxes cancel to machine precision, whereas chain-rule finite differences lose telescoping symmetry and drift. This geometric flux-telescoping property is why nearly all industrial aerodynamics solvers use FVM on complex curved aircraft meshes.",
      takeaway:
        "Shared interior face fluxes cancel to machine precision in FVM regardless of cell skewness, whereas non-conservative FDM drifts.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\sum_{i}\\int_{\\Omega_i}\\nabla\\cdot\\mathbf{F}\\,dV = \\sum_{i}\\sum_{f\\in\\partial\\Omega_i} \\mathbf{F}_f\\cdot\\mathbf{n}_f A_f = \\sum_{f\\in\\partial\\Omega_{\\text{ext}}} F_f",
        note:
          "Gauss's divergence theorem guarantees $F_{L\\to R} + F_{R\\to L} = 0$ on every internal face [@ferziger2020; @cfo2025].",
        citations: ["ferziger2020", "cfo2025", "leveque2002"]
      }
    },
    {
      id: "d2q9-bgk-weights",
      title: "D2Q9 Lattice Boltzmann & Exact Weights",
      body:
        "Instead of solving PDEs on skewed cells, Lattice Boltzmann (D2Q9) collides nine directional particle populations toward equilibrium at rate τ and streams them to neighbors. Above, eddies shed behind the cylinder; below, the 9-arrow star shows particle weights. Drag the f₀..f₈ Probe into the wake to inspect viscous shear via non-equilibrium imbalance.",
      tryPrompt:
        "Drag the **f₀..f₈ Probe** into the cylinder wake (or adjust **τ** / **u₀**) to inspect non-equilibrium viscous shear `‖f − f^eq‖₂`.",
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
          "Drag the **f₀..f₈ Probe** ≥ 4 lattice cells into the wake or adjust `τ` / `u₀` to inspect live BGK relaxation.",
        check: (sim, params) =>
          Math.hypot(sim.lbmProbeX - 22, sim.lbmProbeY - 12) >= 4 ||
          Math.abs(Number(params.tau ?? 0.58) - 0.58) >= 0.04 ||
          Math.abs(Number(params.uInlet ?? 0.105) - 0.105) >= 0.015,
        progressText: (sim) => {
          const probe = probeD2Q9Node(sim.lbm, sim.lbmProbeX, sim.lbmProbeY);
          const dist = Math.hypot(sim.lbmProbeX - 22, sim.lbmProbeY - 12);
          return `Probe (${probe.ix},${probe.iy}) · Δ=${dist.toFixed(1)} cells · ||f−f^eq||₂=${probe.nonEqNorm.toExponential(1)}`;
        }
      },
      whyExplanation:
        "In Lattice Boltzmann, macroscopic fluid flow emerges from colliding nine discrete particle populations toward local equilibrium and streaming them to adjacent cells. Inside the cylinder wake, the non-equilibrium gap between streamed populations and equilibrium directly measures viscous shear stress. Because every update is local and explicit, LBM maps cleanly onto massively parallel GPUs.",
      takeaway:
        "D2Q9 BGK relaxation and neighbor streaming recover viscous Navier-Stokes wakes using exact fourth-order quadrature weights.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "w_0 = \\frac{4}{9},\\; w_{1..4} = \\frac{1}{9},\\; w_{5..8} = \\frac{1}{36}, \\qquad c_s^2 = \\frac{1}{3}, \\qquad \\nu = c_s^2(\\tau - 0.5)",
        note:
          "Isotropic fourth-order quadrature gives exact Chapman-Enskog viscosity $\\nu = \\frac{1}{3}(\\tau - 0.5)$ [@kruger2017lbm].",
        citations: ["kruger2017lbm"]
      }
    },
    {
      id: "poiseuille-validation",
      title: "Halfway Bounce-Back & Analytical Parity",
      body:
        "Next, let's verify how a square lattice enforces zero slip along solid walls without curved meshes. Reversing particles back along solid links (halfway bounce-back) places the effective wall midway between nodes. Watch the orange LBM dots settle onto the white analytical Poiseuille parabola, then adjust τ and answer the check.",
      tryPrompt:
        "Watch the orange LBM dots converge onto the white analytical parabola, adjust `τ`, and answer the concept check.",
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
          "In the D2Q9 lattice Boltzmann stencil, what are the exact diagonal weights $w_{5..8}$ and kinematic viscosity $\\nu$?",
        options: [
          "$w_{5..8} = 1/36$ and $\\nu = \\frac{1}{3}(\\tau - 0.5)$",
          "$w_{5..8} = 1/18$ and $\\nu = \\frac{1}{2}(\\tau - 0.5)$",
          "$w_{5..8} = 1/9$ and $\\nu = \\tau / 3$"
        ],
        correctIndex: 0,
        hint: "Check the weight readout in the bottom stencil panel: w₀ = 4/9, axial w₁₋₄ = 1/9, and all 9 weights must sum to 1.",
        explanation:
          "D2Q9 weights sum to $4/9 + 4(1/9) + 4(1/36) = 1$, giving $c_s^2 = 1/3$ and Chapman-Enskog viscosity $\\nu = c_s^2(\\tau - 0.5) = \\frac{1}{3}(\\tau - 0.5)$."
      },
      whyExplanation:
        "Reversing incoming particle populations along solid links places the effective zero-velocity wall exactly halfway between solid and fluid lattice nodes. As the channel equilibrates, the orange LBM speed markers land squarely on the white analytical parabola. Validating discrete wall rules against exact Poiseuille flow guarantees no hidden slip corrupts shear predictions.",
      takeaway:
        "Halfway bounce-back places the no-slip wall midway between lattice nodes, reproducing the exact analytical Poiseuille parabola.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "u(y) = \\frac{F_x}{2\\nu}(y - y_{\\text{bot}})(y_{\\text{top}} - y), \\qquad y_{\\text{bot}} = 0.5,\\; y_{\\text{top}} = N_y - 1.5",
        note:
          "Under uniform Guo body forcing $F_x$, halfway bounce-back achieves second-order wall accuracy [@kruger2017lbm].",
        citations: ["kruger2017lbm"]
      }
    },
    {
      id: "xlb-vram-yplus",
      title: "The 3D Uniform-Grid VRAM & y+ Trap",
      body:
        "Uniform LBM excels on GPUs, so why does it struggle on full 3D aircraft wings? Because square voxels cannot stretch thin only near walls, halving voxel size Δx multiplies 3D memory by eight, slamming past 24 GB VRAM long before resolving y⁺ ≤ 1. Shrink Voxel Δx toward the wall to compare the overflowing red bar against compact green stretched FVM.",
      tryPrompt:
        "Drag **Voxel Δx** down toward the wall (≤ 2.5 mm) to try resolving the boundary layer and watch VRAM explode past 24 GB!",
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
          "Shrink **Voxel Δx** to ≤ 2.5 mm (via handle or slider) to see 3D uniform LBM exceed the 24 GB GPU limit.",
        check: (sim, params) => getEffectiveVoxelMm(sim, params) <= 2.5,
        progressText: (sim, params) => {
          const vox = getEffectiveVoxelMm(sim, params);
          const reExp = clamp(Number(params.reynoldsExp ?? 6.7), 5.0, 7.2);
          const b = compute3DLbmVramBudget({ voxelSizeMm: vox, reynolds: Math.pow(10, reExp) });
          return `Δx=${vox.toFixed(2)} mm (target ≤ 2.5) · VRAM=${b.vramGbFp32.toFixed(1)} GB · y⁺=${Math.round(b.yPlusUniform)}`;
        }
      },
      whyExplanation:
        "Uniform 3D Cartesian voxels cannot stretch thin normal to a wing wall while staying wide along the surface, so halving voxel size multiplies 3D cell count and GPU memory by eight. Trying to resolve thin aircraft boundary layers inside a 24 GB GPU immediately blows past memory limits, trapping uniform grids at coarse y+ values. That cubic memory wall explains why production aerodynamics solvers pair stretched body-fitted grids or adaptive octrees with wall models.",
      takeaway:
        "Cubic uniform-grid scaling traps 24 GB 3D LBM at y⁺ > 300, whereas stretched body-fitted FVM resolves y⁺ ≤ 1 in ~1.1 GB.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\text{VRAM}_{\\text{D3Q19}} \\approx 184\\,\\text{B} \\times \\frac{V_{\\text{domain}}}{\\Delta x^3}, \\qquad y^+ = \\frac{(\\Delta x / 2)\\,u_\\tau}{\\nu}",
        note:
          "Halving $\\Delta x$ multiplies 3D uniform VRAM by $8\\times$, whereas anisotropic FVM inflates wall cells only normal to the surface [@kruger2017lbm; @leveque2002].",
        citations: ["kruger2017lbm", "leveque2002"]
      }
    }
  ],
  diveDeeper: [
    {
      id: "gauss-fvm-conservation",
      title: "Discrete Gauss Conservation & Skewed Fluxes",
      category: "theory",
      formula:
        "\\sum_{i}\\int_{\\Omega_i}\\nabla\\cdot\\mathbf{F}\\,dV = \\sum_{i}\\sum_{f\\in\\partial\\Omega_i} F_f = \\sum_{f\\in\\partial\\Omega_{\\text{ext}}} F_f",
      markdown:
        "Because every internal face $f$ is shared by two adjacent cells $L$ and $R$ with opposite outward normals $\\mathbf{n}_L = -\\mathbf{n}_R$, using a single-valued numerical flux $\\hat{\\mathbf{F}}_f$ guarantees exact pairwise cancellation $F_{L\\to R} + F_{R\\to L} = 0$ even on heavily skewed unstructured quads [@ferziger2020; @cfo2025]. Non-conservative chain-rule FDM lacks metric-identity telescoping and generates spurious sources proportional to cell skewness [@leveque2002].",
      citations: ["ferziger2020", "leveque2002", "cfo2025"]
    },
    {
      id: "d2q9-chapman-enskog",
      title: "D2Q9 BGK Quadrature & Chapman-Enskog Limit",
      category: "theory",
      formula:
        "f_q^{\\text{eq}} = w_q\\rho\\left(1 + 3\\,\\mathbf{c}_q\\cdot\\mathbf{u} + \\frac{9}{2}(\\mathbf{c}_q\\cdot\\mathbf{u})^2 - \\frac{3}{2}|\\mathbf{u}|^2\\right), \\quad \\nu = \\frac{1}{3}\\left(\\tau - \\frac{1}{2}\\right)",
      markdown:
        "The `D2Q9` velocity set uses $w_0 = 4/9$, axial $w_{1..4} = 1/9$, and diagonal $w_{5..8} = 1/36$ so that discrete velocity moments recover exact fourth-order isotropy of the Navier-Stokes momentum tensor in the low-Mach limit $Ma = u/c_s \\ll 1$ [@kruger2017lbm]. Stability requires $\\tau > 0.5$ and $u \\lesssim 0.15$ lattice units.",
      citations: ["kruger2017lbm"]
    },
    {
      id: "uniform-lbm-yplus-budget",
      title: "Cubic Memory Scaling vs Anisotropic Boundary Layers",
      category: "systems",
      formula:
        "\\text{VRAM}_{\\text{D3Q19}} \\approx 184\\,\\text{B} \\times \\frac{V_{\\text{domain}}}{\\Delta x^3}, \\qquad y^+ = \\frac{(\\Delta x / 2)\\,u_\\tau}{\\nu}",
      markdown:
        "At $Re \\approx 5\\times 10^6$, achieving $y^+ \\le 1$ requires $\\Delta y_1 \\sim 10\\,\\mu\\text{m}$. Uniform 3D Cartesian voxels cannot stretch along walls, so halving $\\Delta x$ multiplies VRAM by $8\\times$. Under a 24 GB GPU budget, uniform LBM is trapped at $y^+ \\approx 300\\text{–}560+$ unless augmented with hierarchical octree refinement or wall functions [@ferziger2020; @kruger2017lbm].",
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

    if (mode === "fvm_fdm") {
      const showAudit = hasLayer(state, "fvm_audit");
      state.sim.fvmShowAudit = showAudit;
      const topH = showAudit ? Math.floor((outer.h - 12) * 0.68) : outer.h;
      const innerX = outer.x + 12;
      const innerY = outer.y + 36;
      const innerW = Math.max(60, outer.w - 24);
      const innerH = Math.max(60, topH - 48);
      const sq = Math.min(innerW * 0.72, innerH * (showAudit ? 0.9 : 0.82));
      const ox = innerX + (innerW - sq) * 0.5;
      const oy = innerY + (innerH - sq) * (showAudit ? 0.5 : 0.42);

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
          x: clamp(fmx, outer.x + 20, outer.x + outer.w - 20),
          y: clamp(fmy, outer.y + 42, outer.y + topH - 18),
          radius: 7,
          label: "Shared Face"
        }
      ];
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    if (mode === "lbm") {
      const topH = Math.floor((outer.h - 12) * 0.66);
      const innerX = outer.x + 12;
      const innerY = outer.y + 36;
      const innerW = Math.max(60, outer.w - 24);
      const innerH = Math.max(60, topH - 48);
      const cellW = innerW / state.sim.lbm.nx;
      const cellH = innerH / state.sim.lbm.ny;

      const handles: DragHandle[] = [
        {
          id: "lbmProbe",
          x: innerX + (state.sim.lbmProbeX + 0.5) * cellW,
          y: innerY + (state.sim.lbm.ny - 1 - state.sim.lbmProbeY + 0.5) * cellH,
          radius: 8,
          label: "f₀..f₈ Probe"
        }
      ];

      if (state.sim.lbm.mode === "cylinder") {
        handles.push({
          id: "cylinder",
          x: innerX + (state.sim.lbm.cylX + 0.5) * cellW,
          y: innerY + (state.sim.lbm.ny - 1 - state.sim.lbm.cylY + 0.5) * cellH,
          radius: 9,
          label: "Cylinder"
        });
      }
      return handles.filter((h) => isHandleFocused(state, h.id));
    }

    // vram_trap mode
    const topH = Math.floor((outer.h - 12) * 0.6);
    const innerX = outer.x + 12;
    const innerY = outer.y + 36;
    const innerW = Math.max(60, outer.w - 24);
    const innerH = Math.max(60, topH - 48);
    const wallY = innerY + innerH - 18;
    const voxMm = getEffectiveVoxelMm(state.sim, state.params);
    const t = clamp((voxMm - 0.2) / 5.8, 0, 1);
    const px = lerp(10, Math.max(24, innerH - 36), t);

    const handles: DragHandle[] = [
      {
        id: "voxelHeight",
        x: innerX + innerW * 0.3,
        y: wallY - px,
        radius: 9,
        label: "Voxel Δx"
      },
      {
        id: "wallGauge",
        x: innerX + innerW * 0.72,
        y: wallY - clamp(px * 0.5, 8, innerH - 42),
        radius: 7,
        label: "y+ Gauge"
      }
    ];
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);

    if (handleId === "vertex") {
      const showAudit = sim.fvmShowAudit;
      const topH = showAudit ? Math.floor((outer.h - 12) * 0.68) : outer.h;
      const innerX = outer.x + 12;
      const innerY = outer.y + 36;
      const innerW = Math.max(60, outer.w - 24);
      const innerH = Math.max(60, topH - 48);
      const sq = Math.min(innerW * 0.72, innerH * (showAudit ? 0.9 : 0.82));
      const ox = innerX + (innerW - sq) * 0.5;
      const oy = innerY + (innerH - sq) * (showAudit ? 0.5 : 0.42);
      sim.vertexX = clamp((ctx.x - ox) / sq, 0.18, 0.82);
      sim.vertexY = clamp(1 - (ctx.y - oy) / sq, 0.18, 0.82);
      return;
    }

    if (handleId === "faceProbe") {
      const showAudit = sim.fvmShowAudit;
      const topH = showAudit ? Math.floor((outer.h - 12) * 0.68) : outer.h;
      const innerX = outer.x + 12;
      const innerY = outer.y + 36;
      const innerW = Math.max(60, outer.w - 24);
      const innerH = Math.max(60, topH - 48);
      const sq = Math.min(innerW * 0.72, innerH * (showAudit ? 0.9 : 0.82));
      const ox = innerX + (innerW - sq) * 0.5;
      const oy = innerY + (innerH - sq) * (showAudit ? 0.5 : 0.42);
      const fx = (ctx.x - ox) / sq;
      const fy = 1 - (ctx.y - oy) / sq;
      // Pick closest shared face 0..3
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
      const topH = Math.floor((outer.h - 12) * 0.66);
      const innerX = outer.x + 12;
      const innerY = outer.y + 36;
      const innerW = Math.max(60, outer.w - 24);
      const innerH = Math.max(60, topH - 48);
      const ix = clamp(((ctx.x - innerX) / innerW) * sim.lbm.nx - 0.5, 2, sim.lbm.nx - 3);
      const iy = clamp(
        sim.lbm.ny - 1 - ((ctx.y - innerY) / innerH) * sim.lbm.ny + 0.5,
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
      const topH = Math.floor((outer.h - 12) * 0.6);
      const innerY = outer.y + 36;
      const innerH = Math.max(60, topH - 48);
      const wallY = innerY + innerH - 18;
      const maxPx = Math.max(24, innerH - 36);
      const dist = wallY - ctx.y;
      const t = clamp((dist - 10) / (maxPx - 10), 0, 1);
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
      const topH = showAudit ? Math.floor((outer.h - 12) * 0.68) : outer.h;
      const botY = outer.y + topH + 12;
      const botH = outer.h - topH - 12;

      const res = evaluateFourCellFvmVsFdm(state.sim.vertexX, state.sim.vertexY);
      const topInner = drawPanelFrame(
        ctx,
        outer.x,
        outer.y,
        outer.w,
        topH,
        "4-Cell Skewed Quad Mesh: Exact Gauss Flux Telescoping",
        `Vertex=(${res.vertex.x.toFixed(2)}, ${res.vertex.y.toFixed(2)}) · Skew=${Math.round(res.meanSkewness * 100)}%`,
        PALETTE.green
      );

      const sq = Math.min(topInner.w * 0.72, topInner.h * (showAudit ? 0.9 : 0.82));
      const ox = topInner.x + (topInner.w - sq) * 0.5;
      const oy = topInner.y + (topInner.h - sq) * (showAudit ? 0.5 : 0.42);
      const toPx = (x: number, y: number): [number, number] => [ox + x * sq, oy + (1 - y) * sq];

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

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
          font: "600 9.5px ui-monospace, monospace"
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
        topInner.y + 13,
        { color: PALETTE.purple, border: `${PALETTE.purple}66` }
      );
      if (!showAudit) {
        drawPillLabel(
          ctx,
          `FVM Error: ${res.fvmGlobalConservationError.toExponential(1)} (exact)`,
          topInner.x + 10,
          topInner.y + topInner.h - 15,
          { align: "left", color: PALETTE.green, border: `${PALETTE.green}66` }
        );
        drawPillLabel(
          ctx,
          `FDM Drift: ${res.fdmGlobalConservationError.toExponential(2)}`,
          topInner.x + topInner.w - 10,
          topInner.y + topInner.h - 15,
          {
            align: "right",
            color: res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue,
            border: `${res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue}66`
          }
        );
      }
      ctx.restore();

      // Bottom summary panel comparing FVM vs FDM conservation residuals
      if (showAudit) {
        const botInner = drawPanelFrame(
          ctx,
          outer.x,
          botY,
          outer.w,
          botH,
          "Global Conservation Audit: ∑ Cell Fluxes vs Boundary Integral",
          `Boundary Flux ∫F·n ds = ${res.boundaryFluxTotal.toFixed(4)}`,
          PALETTE.blue
        );

        const stackCards = botInner.w < 460;
        if (stackCards) {
          const cardH = Math.max(44, (botInner.h - 12) * 0.5);
          const cw = botInner.w;
          const cy1 = botInner.y + 2;
          const cy2 = cy1 + cardH + 8;
          drawRoundedBox(ctx, botInner.x, cy1, cw, cardH, 10, {
            fill: "rgba(27, 175, 122, 0.08)",
            stroke: `${PALETTE.green}66`
          });
          drawRoundedBox(ctx, botInner.x, cy2, cw, cardH, 10, {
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
          const mw = Math.max(80, cw - 24);
          ctx.font = "700 10.5px Inter, sans-serif";
          ctx.fillStyle = PALETTE.green;
          ctx.fillText("Conservative FVM (Telescoping)", botInner.x + 12, cy1 + 14, mw);
          ctx.font = "600 9.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(
            `∑ F_cell = ${res.fvmSumCellFluxes.toFixed(6)} · Err = ${res.fvmGlobalConservationError.toExponential(1)}`,
            botInner.x + 12,
            cy1 + 31,
            mw
          );

          ctx.font = "700 10.5px Inter, sans-serif";
          ctx.fillStyle = res.fdmGlobalConservationError > 1e-4 ? PALETTE.red : PALETTE.blue;
          ctx.fillText("Non-Conservative FDM (Chain-Rule)", botInner.x + 12, cy2 + 14, mw);
          ctx.font = "600 9.5px ui-monospace, monospace";
          ctx.fillStyle = PALETTE.ink;
          ctx.fillText(
            `∑ J·div = ${res.fdmSumCellIntegrals.toFixed(6)} · Drift = ${res.fdmGlobalConservationError.toExponential(1)}`,
            botInner.x + 12,
            cy2 + 31,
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
          labelOffsetY: h.y < topInner.y + 34 ? 22 : -22
        });
      }
      return;
    }

    // ========================================================================
    // MODE B: Live 48x24 D2Q9 Lattice Boltzmann BGK Solver
    // ========================================================================
    if (mode === "lbm") {
      const topH = Math.floor((outer.h - 12) * 0.66);
      const botY = outer.y + topH + 12;
      const botH = outer.h - topH - 12;
      const lbm = state.sim.lbm;

      const topInner = drawPanelFrame(
        ctx,
        outer.x,
        outer.y,
        outer.w,
        topH,
        `Live 48×24 D2Q9 BGK Solver: ${lbm.mode === "cylinder" ? "Cylinder Wake & Halfway Bounce-Back" : "Poiseuille Channel"}`,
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
        drawPillLabel(ctx, "White: Analytical Parabola · Dots: LBM", xBase, topInner.y + 16, {
          color: PALETTE.ink,
          border: PALETTE.line
        });
      }

      ctx.restore();

      // Bottom panel: Live 9-population f0..f8 velocity star at draggable probe
      const probe = probeD2Q9Node(lbm, state.sim.lbmProbeX, state.sim.lbmProbeY);
      const botInner = drawPanelFrame(
        ctx,
        outer.x,
        botY,
        outer.w,
        botH,
        `9-Velocity D2Q9 Stencil @ Node (${probe.ix}, ${probe.iy})`,
        `ρ=${probe.rho.toFixed(4)} · u=(${probe.ux.toFixed(3)}, ${probe.uy.toFixed(3)})`,
        PALETTE.purple
      );

      const starCx = botInner.x + Math.min(82, botInner.w * 0.22);
      const starCy = botInner.cy + 2;
      const starR = Math.max(22, Math.min(botInner.h * 0.36, 38));

      for (let q = 1; q < 9; q++) {
        const lenScale = clamp(probe.f[q] / D2Q9_WEIGHTS[q], 0.4, 1.6);
        const tx = starCx + D2Q9_CX[q] * starR * lenScale;
        const ty = starCy - D2Q9_CY[q] * starR * lenScale;
        drawArrow(ctx, starCx, starCy, tx, ty, {
          color: q <= 4 ? PALETTE.blue : PALETTE.orange,
          lineWidth: 1.8,
          headLen: 5
        });
      }
      ctx.fillStyle = PALETTE.ink;
      ctx.beginPath();
      ctx.arc(starCx, starCy, clamp(probe.f[0] * 14, 3, 8), 0, Math.PI * 2);
      ctx.fill();

      // Right side text summary of exact weights + non-equilibrium norm
      const infoX = starCx + starR + 20;
      const infoW = Math.max(80, botInner.x + botInner.w - infoX - 8);
      ctx.save();
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.font = "600 10.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.ink;
      ctx.fillText(
        `w₀=4/9 (${probe.f[0].toFixed(3)})  w₁₋₄=1/9  w₅₋₈=1/36`,
        infoX,
        botInner.y + 18,
        infoW
      );
      ctx.fillStyle = PALETTE.sub;
      ctx.fillText(
        `c_s² = 1/3 · ν = c_s²(τ − 0.5) = ${(D2Q9_CS2 * (lbm.tau - 0.5)).toFixed(4)}`,
        infoX,
        botInner.y + 38,
        infoW
      );
      ctx.fillStyle = PALETTE.purple;
      ctx.fillText(
        `‖f − f^eq‖₂ = ${probe.nonEqNorm.toExponential(2)} (viscous shear)`,
        infoX,
        botInner.y + 58,
        infoW
      );
      ctx.restore();

      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "cylinder" ? PALETTE.orange : PALETTE.purple,
          labelOffsetY: h.y < topInner.y + 34 ? 22 : -22
        });
      }
      return;
    }

    // ========================================================================
    // MODE C: 3D LBM Uniform Voxel VRAM & y+ Trap (XLB vs Stretched FVM)
    // ========================================================================
    const topH = Math.floor((outer.h - 12) * 0.6);
    const botY = outer.y + topH + 12;
    const botH = outer.h - topH - 12;

    const reExp = clamp(Number(state.params.reynoldsExp ?? 6.5), 5.0, 7.2);
    const voxMm = getEffectiveVoxelMm(state.sim, state.params);
    const budget = compute3DLbmVramBudget({
      voxelSizeMm: voxMm,
      reynolds: Math.pow(10, reExp)
    });

    const topInner = drawPanelFrame(
      ctx,
      outer.x,
      outer.y,
      outer.w,
      topH,
      "Uniform 3D Cartesian Voxels (XLB) vs Stretched Body-Fitted FVM",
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
      topInner.y + 14,
      budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
    );
    drawBadge(
      ctx,
      `Stretched FVM: y⁺=${budget.fvmYPlus.toFixed(2)}`,
      splitX + (topInner.x + topInner.w - splitX) * 0.5,
      topInner.y + 14,
      PALETTE.green
    );
    ctx.restore();

    // Bottom panel: 24 GB VRAM ceiling meter
    const botInner = drawPanelFrame(
      ctx,
      outer.x,
      botY,
      outer.w,
      botH,
      "24 GB GPU Memory Ceiling (D3Q19 = 184 B/voxel)",
      `${(budget.nVoxelsTotal / 1e6).toFixed(1)}M voxels`,
      budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
    );

    const barMax = Math.max(40, budget.vramGbFp32 * 1.12);
    const barW = botInner.w - 20;
    const capPx = (24 / barMax) * barW;
    const usedPx = clamp((budget.vramGbFp32 / barMax) * barW, 4, barW);
    const fvmPx = clamp((budget.fvmVramGb / barMax) * barW, 4, barW);

    drawRoundedBox(ctx, botInner.x + 10, botInner.y + 14, barW, 20, 6, {
      fill: PALETTE.soft,
      stroke: PALETTE.line
    });
    drawRoundedBox(ctx, botInner.x + 10, botInner.y + 14, usedPx, 20, 6, {
      fill: budget.fits24GbGpu ? PALETTE.amber : PALETTE.red
    });
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(botInner.x + 10 + capPx, botInner.y + 8);
    ctx.lineTo(botInner.x + 10 + capPx, botInner.y + 42);
    ctx.stroke();

    drawRoundedBox(ctx, botInner.x + 10, botInner.y + 46, fvmPx, 14, 5, {
      fill: PALETTE.green
    });

    ctx.save();
    ctx.font = "600 10px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.ink;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(
      `3D LBM = ${budget.vramGbFp32.toFixed(1)} GB (${budget.fits24GbGpu ? "fits, but y+ blind!" : "OOM > 24 GB!"}) · 24 GB forces y⁺ ≥ ${Math.round(budget.minFeasibleYPlusAt24Gb)}`,
      botInner.x + 10,
      botInner.y + 74,
      Math.max(80, botInner.w - 20)
    );
    ctx.restore();

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: budget.fits24GbGpu ? PALETTE.amber : PALETTE.red,
        labelOffsetY: h.y < topInner.y + 34 ? 22 : -22
      });
    }
  },
  Inspector: Lab16Inspector
};
