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
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  hasLayer,
  humanizeCanvasLabel,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  computeTurbGridScaling,
  evaluateLes128Field,
  trainNutSgdComparison,
  type Les128Result,
  type NutSgdResult
} from "../../sim/cfdAeroThermo";

export interface TurbulenceClosureNutSim {
  probeXFrac: number; // [0.05..0.95] along x in [0, 2pi] in LES mode
  probeYFrac: number; // [0.05..0.95] across wake y in [-1, 1] in nut_sgd mode
  kcOverride: number | null;
  reOverride: number | null;
  epochsOverride: number | null;
  lastParamKc: number;
  lastParamRe: number;
  lastParamEpochs: number;
  lastLesKey: string;
  cachedLes: Les128Result | null;
  lastSgdKey: string;
  cachedSgd: NutSgdResult | null;
  _scalingInner?: { x: number; y: number; w: number; h: number };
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

function getEffectiveKc(sim: TurbulenceClosureNutSim, params: LabParams): number {
  const p = Number(params.cutoffKc ?? 18);
  if (Math.abs(p - sim.lastParamKc) > 1e-6) {
    sim.kcOverride = null;
    sim.lastParamKc = p;
  }
  return clamp(Math.round(sim.kcOverride ?? p), 2, 128);
}

function getEffectiveEpochs(sim: TurbulenceClosureNutSim, params: LabParams): number {
  const p = Number(params.sgdEpochs ?? 180);
  if (Math.abs(p - sim.lastParamEpochs) > 1e-6) {
    sim.epochsOverride = null;
    sim.lastParamEpochs = p;
  }
  return clamp(Math.round(sim.epochsOverride ?? p), 10, 300);
}

function getEffectiveReExp(sim: TurbulenceClosureNutSim, params: LabParams): number {
  const p = Number(params.reynoldsExp ?? 6.0);
  if (Math.abs(p - sim.lastParamRe) > 1e-6) {
    sim.reOverride = null;
    sim.lastParamRe = p;
  }
  return clamp(sim.reOverride ?? p, 4.5, 8.0);
}

function getLesResult(sim: TurbulenceClosureNutSim, params: LabParams): Les128Result {
  const kc = getEffectiveKc(sim, params);
  const reExp = getEffectiveReExp(sim, params);
  const key = `${kc}|${reExp.toFixed(2)}`;
  if (sim.cachedLes && sim.lastLesKey === key) {
    return sim.cachedLes;
  }
  const res = evaluateLes128Field({ cutoffKc: kc, reynoldsExp: reExp, nGrid: 512 });
  sim.cachedLes = res;
  sim.lastLesKey = key;
  return res;
}

function getSgdResult(sim: TurbulenceClosureNutSim, params: LabParams): NutSgdResult {
  const epochs = getEffectiveEpochs(sim, params);
  const wallClamp = Boolean(params.wallClamp ?? true);
  const useGlobalCamber = Boolean(params.useGlobalCamber ?? true);
  const key = `${epochs}|${wallClamp}|${useGlobalCamber}`;
  if (sim.cachedSgd && sim.lastSgdKey === key) {
    return sim.cachedSgd;
  }
  const res = trainNutSgdComparison({ epochs, wallClamp, useGlobalCamber });
  sim.cachedSgd = res;
  sim.lastSgdKey = key;
  return res;
}

function splitPanels(outer: SafeRect) {
  const gap = outer.h < 320 ? 8 : 12;
  const topH = Math.floor((outer.h - gap) * 0.52);
  const botY = outer.y + topH + gap;
  const botH = outer.h - topH - gap;
  return {
    topBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
    botBox: { x: outer.x, y: botY, w: outer.w, h: botH }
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
  const ih = Math.max(40, box.h - headerH - pad);
  return { x: ix, y: iy, w: iw, h: ih, cx: ix + iw * 0.5, cy: iy + ih * 0.5, fullW, fullH };
}

function formatSci(n: number): string {
  if (n >= 1e12) return `${(n / 1e12).toFixed(1)}T`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
  return Math.round(n).toString();
}

const Lab18Inspector: React.FC<LabInspectorProps<TurbulenceClosureNutSim>> = ({
  sim,
  params
}) => {
  const mode = String(params.mode ?? "les");

  if (mode === "les") {
    const reExp = getEffectiveReExp(sim, params);
    const scaling = computeTurbGridScaling(Math.pow(10, reExp));
    const les = getLesResult(sim, params);

    const W = 264;
    const H = 134;
    const padL = 34;
    const padR = 12;
    const padT = 14;
    const padB = 22;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const xOfRe = (r: number) => padL + ((clamp(Math.log10(r), 4, 8) - 4) / 4) * pw;
    const yOfCells = (n: number) => {
      const ln = clamp(Math.log10(Math.max(1e4, n)), 4, 18);
      return padT + ph - ((ln - 4) / 14) * ph;
    };

    const linePts = (sel: (p: (typeof scaling.curve)[number]) => number) =>
      scaling.curve.map((pt) => `${xOfRe(pt.reynolds).toFixed(1)},${yOfCells(sel(pt)).toFixed(1)}`).join(" ");

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
        `CFD Grid Scaling log₁₀(Cells) at Re = 10^${reExp.toFixed(1)}`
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
          x1: xOfRe(scaling.reynolds),
          y1: padT,
          x2: xOfRe(scaling.reynolds),
          y2: padT + ph,
          stroke: PALETTE.mute,
          strokeDasharray: "3 3",
          strokeWidth: 1
        }),
        React.createElement("polyline", { points: linePts((p) => p.dns), fill: "none", stroke: PALETTE.red, strokeWidth: 2 }),
        React.createElement("polyline", { points: linePts((p) => p.wrles), fill: "none", stroke: PALETTE.orange, strokeWidth: 2 }),
        React.createElement("polyline", { points: linePts((p) => p.wmles), fill: "none", stroke: PALETTE.blue, strokeWidth: 2 }),
        React.createElement("polyline", { points: linePts((p) => p.rans), fill: "none", stroke: PALETTE.green, strokeWidth: 2 }),
        [4, 11, 18].map((expCells) =>
          React.createElement(
            "text",
            {
              key: expCells,
              x: padL - 4,
              y: yOfCells(Math.pow(10, expCells)) + 3,
              textAnchor: "end",
              fontSize: "8",
              fill: PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            `10^${expCells}`
          )
        ),
        [4, 5, 6, 7, 8].map((e) =>
          React.createElement(
            "text",
            {
              key: e,
              x: xOfRe(Math.pow(10, e)),
              y: H - 5,
              textAnchor: "middle",
              fontSize: "8.5",
              fill: PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            `10^${e}`
          )
        ),
        React.createElement("text", { x: padL + 4, y: padT + 10, fontSize: "8.5", fill: PALETTE.red, fontFamily: "ui-monospace, monospace" }, "DNS Re^(9/4)"),
        React.createElement("text", { x: padL + 4, y: padT + 20, fontSize: "8.5", fill: PALETTE.orange, fontFamily: "ui-monospace, monospace" }, "WRLES Re^(13/7)"),
        React.createElement("text", { x: padL + 4, y: padT + 30, fontSize: "8.5", fill: PALETTE.blue, fontFamily: "ui-monospace, monospace" }, "WMLES Re"),
        React.createElement("text", { x: padL + 4, y: padT + 40, fontSize: "8.5", fill: PALETTE.green, fontFamily: "ui-monospace, monospace" }, "RANS ln(Re)")
      ),
      React.createElement(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: "5px",
            fontSize: "10px",
            fontFamily: "ui-monospace, monospace"
          }
        },
        [
          ["DNS", formatSci(scaling.dns), PALETTE.red],
          ["WRLES", formatSci(scaling.wrles), PALETTE.orange],
          ["WMLES", formatSci(scaling.wmles), PALETTE.blue],
          ["RANS", formatSci(scaling.rans), PALETTE.green]
        ].map(([lbl, val, col]) =>
          React.createElement(
            "div",
            {
              key: lbl,
              style: {
                padding: "4px 6px",
                borderRadius: "6px",
                background: "#f8fafc",
                border: `1px solid ${PALETTE.line}`,
                display: "flex",
                justifyContent: "space-between"
              }
            },
            React.createElement("span", { style: { color: col, fontWeight: 600 } }, lbl),
            React.createElement("span", { style: { color: PALETTE.ink, fontWeight: 700 } }, val)
          )
        )
      ),
      React.createElement(
        "div",
        { style: { fontSize: "10px", color: PALETTE.mute, fontFamily: "ui-monospace, monospace" } },
        `Parseval |tot-(res+sgs)| = ${les.parsevalResidual.toExponential(1)}`
      )
    );
  }

  // SA νₜ Inspector: Analytical SGD Metrics Comparison
  const sgd = getSgdResult(sim, params);
  const bars: [string, number, string][] = [
    ["Mean Null", sgd.nullRelL2, PALETTE.slate],
    ["Linear MSE", sgd.linearRelL2, PALETTE.red],
    ["SignedLog1p", sgd.signedLogRelL2, PALETTE.green]
  ];

  const W = 264;
  const H = 104;

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      `SA νₜ Heavy-Tail (${sgd.zeroFracPct.toFixed(0)}% near-zero) Relative L₂`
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
      bars.map(([lbl, val, col], idx) => {
        const y = 14 + idx * 28;
        const barW = val <= 0 ? 0 : clamp(val / 1.05, 0.02, 1) * 145;
        return React.createElement(
          "g",
          { key: lbl },
          React.createElement(
            "text",
            { x: 8, y: y + 12, fontSize: "9.5", fill: PALETTE.ink, fontFamily: "ui-monospace, monospace" },
            lbl
          ),
          React.createElement("rect", {
            x: 84,
            y: y + 1,
            width: barW,
            height: 15,
            rx: 4,
            fill: col,
            opacity: 0.88
          }),
          React.createElement(
            "text",
            {
              x: 84 + barW + 6,
              y: y + 12,
              fontSize: "9.5",
              fontWeight: "700",
              fill: col,
              fontFamily: "ui-monospace, monospace"
            },
            val.toFixed(3)
          )
        );
      })
    ),
    React.createElement(
      "div",
      {
        style: {
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "6px",
          fontSize: "10px",
          fontFamily: "ui-monospace, monospace"
        }
      },
      React.createElement(
        "div",
        {
          style: {
            padding: "5px 7px",
            borderRadius: "6px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `Log-MAE Lin: ${sgd.linearLogMae.toFixed(2)}`
      ),
      React.createElement(
        "div",
        {
          style: {
            padding: "5px 7px",
            borderRadius: "6px",
            background: "#f8fafc",
            border: `1px solid ${PALETTE.line}`
          }
        },
        `Log-MAE SLog: ${sgd.signedLogLogMae.toFixed(2)}`
      )
    )
  );
};

export const lab18TurbulenceClosureNut: LabDefinition<TurbulenceClosureNutSim> = {
  slug: "turbulence-hierarchy-nut-loss",
  code: "1.8",
  pillarId: "pillar1",
  title: "Turbulence Hierarchy, LES Filtering & νₜ Loss",
  shortTitle: "LES & SA νₜ Loss",
  subtitle:
    "128-mode spectral LES filtering, DNS-to-RANS grid scaling, and live analytical-gradient SGD on heavy-tailed Spalart-Allmaras νₜ.",
  tags: ["Physics Theory", "ML Architecture", "2026 Frontier"],
  previewKind: "turbulence",
  controlsSummary:
    "Drag LES cutoff wavenumber k_c or spatial probe; switch to Heavy-Tailed SA νₜ SGD to compare Linear MSE vs SignedLog1p.",
  landmarkPapers: ["pope2000", "ferziger2020", "geotransolver2025", "flare2025"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-dilemma",
      kicker: "Turbulence Physics & ML",
      title: "Why Full-Wing Turbulence Breaks Both Grids and Naive Losses",
      body: "Air swirling over a jetliner wing spans from wingtip vortices down to millimeter eddies, demanding over `10¹⁵` grid cells if solved directly. Engineers must therefore model small unresolved eddies (Large-Eddy Simulation **LES** and **RANS** closures), creating a second puzzle when training fast neural surrogates: closure fields spike sharply in thin wakes while staying near zero everywhere else. On screen right now are a 1D `128`-mode turbulent velocity slice `u(x)` (top) and its wavenumber energy spectrum `E(k)` (bottom).",
      callout: "Notice how big slow eddies carry most of the kinetic energy on the left of E(k), while tiny ripples form a long high-k tail.",
      presetPatch: {
        mode: "les",
        cutoffKc: 18,
        reynoldsExp: 6.0,
        sgdEpochs: 180,
        wallClamp: true,
        useGlobalCamber: true
      },
      visibleLayers: ["field", "spectrum"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-les-split",
      kicker: "LES Spatial Filtering",
      title: "Splitting Big Eddies From Subgrid Swirls at Cutoff k_c",
      body: "Large-Eddy Simulation (`LES`) filters velocity into smooth grid-resolved eddies `ū_LES` (blue curve, `k ≤ k_c`) plus tiny leftover **subgrid-scale (`sgs`)** swirls `u'_sgs` (`k > k_c`, smaller than cell width `Δ`). Those unresolved eddies exert **subgrid shear stress `τ_sgs`** (Pa) on resolved flow, modeled by Smagorinsky eddy viscosity `ν_sgs = (C_S Δ)² |S̄|` (`C_S`: Smagorinsky constant, `|S̄|`: strain rate). By Parseval's identity, total **Turbulent Kinetic Energy (`TKE = ½⟨u'²⟩`)** splits cleanly across cutoff `k_c`.",
      callout: "Raising cutoff k_c = 32 moves more turbulent kinetic energy from the orange subgrid tail into the blue resolved field.",
      presetPatch: {
        mode: "les",
        cutoffKc: 32,
        reynoldsExp: 6.0,
        sgdEpochs: 180,
        wallClamp: true,
        useGlobalCamber: true
      },
      visibleLayers: ["field", "spectrum"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-scaling",
      kicker: "Compute Hierarchy",
      title: "The Grid-Scaling Wall: From DNS to WRLES, WMLES & RANS",
      body: "As **Reynolds number `Re = U L / ν`** (flow inertia divided by molecular viscosity `ν`) climbs toward flight (`10⁷`), the smallest viscous eddy (**Kolmogorov scale `η ~ Re^(−3/4)`**) shrinks rapidly, driving 3D Direct Numerical Simulation (**DNS**) past `10¹⁵` cells (`Re^(9/4)`). Modeling tiny isotropic swirls gives **Wall-Resolved LES (`WRLES`, `Re^(13/7)`)**; modeling the near-wall layer too gives **Wall-Modeled LES (`WMLES`, `Re`)**; averaging all turbulence gives industrial **RANS (`~ln Re`)** via closure fields like Spalart-Allmaras `νₜ/ν`.",
      callout: "On log-log axes, power laws form straight lines: steep red DNS climbs far past flat green RANS at flight Re.",
      presetPatch: {
        mode: "les",
        cutoffKc: 32,
        reynoldsExp: 6.5,
        sgdEpochs: 180,
        wallClamp: true,
        useGlobalCamber: true
      },
      visibleLayers: ["scaling"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.48, ny: 0.50 }
    },
    {
      id: "intro-4-nut-skew",
      kicker: "Closure Modeling",
      title: "Heavy-Tailed Dimensionless νₜ/ν & the Trivial Mean Null",
      body: "In industrial RANS, the Spalart-Allmaras model predicts the dimensionless eddy-viscosity ratio `νₜ/ν` (turbulent viscosity divided by air molecular viscosity `ν ≈ 1.5×10⁻⁵ m²/s`). Across this cross-wake slice (`y ∈ [-1, 1]` cutting from quiet outer flow through the blade wake core at `y = 0`), `92%` of points sit near `10⁻⁶` while narrow wakes (`8%`) spike up to `10²`! We measure **Relative L₂** error (`‖ŷ − y‖₂ / ‖y‖₂`: `0` exact, `1` predicting zero) against the **trivial mean null** (predicting one constant average everywhere).",
      callout: "Always benchmark skewed fields against the trivial mean null: red Linear MSE stalls right near that constant baseline.",
      presetPatch: {
        mode: "nut_sgd",
        cutoffKc: 18,
        reynoldsExp: 6.0,
        sgdEpochs: 180,
        wallClamp: false,
        useGlobalCamber: false
      },
      visibleLayers: ["nut"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-mse-collapse",
      kicker: "Training Failure",
      title: "Why Linear MSE + Local Stencils Produce Negative νₜ",
      body: "Watch what happens during **Stochastic Gradient Descent (`SGD`)** across training **epochs** (each epoch = one full pass over the wake dataset). Because squared error amplifies rare `10²` wake peaks by `10¹⁴×` relative to `10⁻⁵` outer points, Linear MSE ignores quiet flow and stalls near the mean null. Worse, unclamped linear models dip into the shaded red `νₜ < 0` zone: a **purely numerical neural artifact** acting like destabilizing anti-friction that injects fake energy into CFD.",
      callout: "Without log scaling and realizability bounds, SGD fits rare spikes lazily and spills into negative eddy viscosity.",
      presetPatch: {
        mode: "nut_sgd",
        cutoffKc: 18,
        reynoldsExp: 6.0,
        sgdEpochs: 40,
        wallClamp: false,
        useGlobalCamber: false
      },
      visibleLayers: ["nut"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-6-signedlog",
      kicker: "Loss & Geometry Fix",
      title: "Three Surgical Fixes: SignedLog1p, Global Camber & νₜ ≥ 0",
      body: "Three fixes restore sharp wake and floor accuracy: **SignedLog1p** (`z = sign(νₜ/ν)·ln(1 + |νₜ/ν|/s)`) uses knee scale `s` to balance gradients across all 8 decades while `sign(...)` keeps smooth pre-clamp slopes; **Global Upstream Camber** tells local wake nodes how upstream blade turning shifted the wake core in `y`; and **Realizability Wall Clamp** enforces `νₜ ≥ 0` physically.",
      callout: "With SignedLog1p, global camber, and νₜ ≥ 0 enabled, green predictions lock onto both the 10⁻⁶ floor and 10² wake peak.",
      presetPatch: {
        mode: "nut_sgd",
        cutoffKc: 18,
        reynoldsExp: 6.0,
        sgdEpochs: 180,
        wallClamp: true,
        useGlobalCamber: true
      },
      visibleLayers: ["nut"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "les",
    cutoffKc: 18,
    reynoldsExp: 6.0,
    sgdEpochs: 180,
    wallClamp: true,
    useGlobalCamber: true
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Closure Laboratory",
      options: [
        { value: "les", label: "128-Mode LES & Scaling" },
        { value: "nut_sgd", label: "Heavy-Tailed SA νₜ SGD" }
      ]
    },
    {
      kind: "slider",
      key: "cutoffKc",
      label: "LES Cutoff Wavenumber (kc)",
      min: 2,
      max: 128,
      step: 1,
      format: (v) => `k = ${Math.round(v)}`,
      visibleWhen: (p) => String(p.mode ?? "les") === "les"
    },
    {
      kind: "slider",
      key: "reynoldsExp",
      label: "Reynolds Number (Re)",
      min: 4.5,
      max: 8.0,
      step: 0.1,
      format: (v) => `10^${v.toFixed(1)}`,
      visibleWhen: (p) => String(p.mode ?? "les") === "les"
    },
    {
      kind: "slider",
      key: "sgdEpochs",
      label: "Analytical SGD Epochs",
      min: 20,
      max: 300,
      step: 10,
      format: (v) => `${Math.round(v)} ep`,
      visibleWhen: (p) => String(p.mode ?? "les") !== "les"
    },
    {
      kind: "toggle",
      key: "useGlobalCamber",
      label: "Global Upstream Camber",
      onLabel: "Global Feature On",
      offLabel: "Local Stencil Only",
      visibleWhen: (p) => String(p.mode ?? "les") !== "les"
    },
    {
      kind: "toggle",
      key: "wallClamp",
      label: "Realizability Wall Clamp",
      onLabel: "νₜ ≥ 0 Enforced",
      offLabel: "Unclamped",
      visibleWhen: (p) => String(p.mode ?? "les") !== "les"
    }
  ],
  presets: [
    {
      id: "coarse-les",
      label: "Coarse LES Filter (kc = 10)",
      description: "Large subgrid Reynolds stress τ_sgs; Smagorinsky eddy viscosity models missing tail.",
      params: { mode: "les", cutoffKc: 10, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true }
    },
    {
      id: "fine-wrles",
      label: "Fine WRLES Filter (kc = 56)",
      description: "Inertial subrange resolved past 94% TKE while dissipation tail remains subgrid.",
      params: { mode: "les", cutoffKc: 56, reynoldsExp: 6.5, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true }
    },
    {
      id: "linear-mse-collapse",
      label: "Linear MSE Collapse on SA νₜ",
      description: "Without SignedLog1p or global camber, MSE hovers near trivial mean null (~0.88 rel L2).",
      params: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: false }
    },
    {
      id: "signedlog1p-recovery",
      label: "SignedLog1p + Global Camber + νₜ≥0",
      description: "Log-space analytical SGD recovers both 1e-6 wall floor and 1e2 wake spike.",
      params: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true }
    }
  ],
  steps: [
    {
      id: "les-128-filtering",
      title: "Resolved Eddies vs. Unresolved Stress",
      body:
        "Start in Large-Eddy Simulation (`LES`) where a sharp filter at cutoff wavenumber `k_c` splits velocity `u(x) = ū_LES(x) + u'_sgs(x)` across 128 Fourier modes. Blue modes below `k_c` are solved explicitly; orange modes above `k_c` are unresolved subgrid stress `τ_sgs` modeled via Smagorinsky `ν_sgs`. Drag **Velocity Probe** along `x` to inspect `ū_LES` vs `u'_sgs`, and raise `k_c ≥ 48` so resolved **Turbulent Kinetic Energy (`TKE`)** exceeds `90%`.",
      tryPrompt:
        "Drag the **Cutoff kc** handle in the spectrum (or slider) to `k ≥ 48` to capture `≥ 90%` of the turbulent kinetic energy.",
      presetPatch: { mode: "les", cutoffKc: 6, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
      visibleControls: ["cutoffKc"],
      visibleLayers: ["field", "spectrum"],
      focusHandles: ["kc", "probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise `LES Cutoff Wavenumber (kc)` to `≥ 48` so resolved TKE exceeds `90%`.",
        check: (sim, params) => {
          const kc = getEffectiveKc(sim as TurbulenceClosureNutSim, params);
          const les = getLesResult(sim as TurbulenceClosureNutSim, params);
          return kc >= 48 && les.resolvedFraction >= 0.90;
        },
        progressText: (sim, params) => {
          const les = getLesResult(sim as TurbulenceClosureNutSim, params);
          return `kc = ${les.cutoffKc} (target ≥ 48) · Resolved TKE = ${(les.resolvedFraction * 100).toFixed(1)}%`;
        }
      },
      whyExplanation:
        "Raising spectral cutoff wavenumber k_c transfers kinetic energy out of the orange unresolved subgrid tail into the blue resolved velocity curve. By Parseval's theorem, energy splits exactly across k_c, showing why finer LES grids leave less stress for the Smagorinsky closure to model.",
      takeaway:
        "Parseval's theorem splits turbulent kinetic energy cleanly at cutoff kc between resolved large eddies and modeled subgrid stresses.",
      formalization: {
        label: "Spatial LES Filtering & Parseval Split",
        formula:
          "\\bar{u}(x) + u'_{\\text{sgs}}(x) = u(x), \\qquad \\langle u'^2 \\rangle = \\langle u'^2_{\\text{res}} \\rangle + \\langle u'^2_{\\text{sgs}} \\rangle",
        note:
          "Sharp spectral filtering at $k_c \\sim \\pi/\\Delta$ decomposes all 128 K41 modes exactly by Parseval's identity, while Smagorinsky models subgrid stress via $\\nu_{\\text{sgs}} = (C_S\\Delta)^2|\\bar{S}|$ [@pope2000; @ferziger2020].",
        citations: ["pope2000", "ferziger2020"]
      }
    },
    {
      id: "dns-to-rans-scaling",
      title: "Why DNS Is Impossible on a Full Wing",
      bridgePages: [
        {
          id: "bridge-les-to-scaling",
          kicker: "Concept Bridge",
          title: "From 1D Cutoff Wavenumber to Full-Wing Grid Complexity",
          body: "Step 1 showed raising `k_c` captures more turbulent kinetic energy (`TKE`), so why not resolve every eddy down to zero modeled stress? Switch now from the 1D wave + `E(k)` plot to a full-screen **log-log complexity chart** where power laws (`N ~ Re^p`) appear as straight lines with slope `p`. Compare **DNS** (resolves down to viscous Kolmogorov scale `η`), **WRLES** (`Wall-Resolved LES`), **WMLES** (`Wall-Modeled LES`), and **RANS** (`~ln Re`).",
          callout: "Every vertical grid step on this log-log chart multiplies cell count by 10,000× (`10⁴` to `10¹⁶`).",
          presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 5.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
          visibleLayers: ["scaling"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Higher flight speeds drive **Reynolds number `Re = U L / ν`** (inertia over kinematic viscosity `ν`) upward, shrinking the smallest viscous **Kolmogorov microscale `η ~ Re^(−3/4)`**. Resolving every 3D swirl directly (**DNS**, Direct Numerical Simulation) therefore needs `(L/η)³ ~ Re^(9/4)` cells, exceeding `10¹⁵` on a wing at `Re = 10⁷`. **WRLES** (`Re^(13/7)`) models tiny outer swirls while resolving walls; **WMLES** (`Re`) models the near-wall layer too; **RANS** (`ln Re`) averages all eddies into closures. Sweep **Re** to `≥ 10^7.0` to hit the DNS supercomputer wall.",
      tryPrompt:
        "Drag the **Re Handle** on the promoted scaling chart to `10^7.0` or higher and compare `DNS` against `RANS`.",
      presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 5.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
      visibleControls: ["reynoldsExp"],
      visibleLayers: ["scaling"],
      focusHandles: ["reynolds"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Sweep `Reynolds Number (Re)` to `≥ 10^7.0` to observe the DNS grid-scaling wall.",
        check: (sim, params) => getEffectiveReExp(sim as TurbulenceClosureNutSim, params) >= 7.0,
        progressText: (sim, params) => {
          const reExp = getEffectiveReExp(sim as TurbulenceClosureNutSim, params);
          const sc = computeTurbGridScaling(Math.pow(10, reExp));
          return `Re = 10^${reExp.toFixed(1)} (target ≥ 10^7.0) · DNS = ${formatSci(sc.dns)} vs RANS = ${formatSci(sc.rans)}`;
        }
      },
      whyExplanation:
        "At flight Reynolds numbers (Re ≥ 10⁷), resolving every Kolmogorov eddy drives 3D DNS past 10¹⁵ cells, far beyond practical supercomputers. That compute wall is why industrial aerodynamics uses RANS closures such as Spalart-Allmaras eddy viscosity νₜ.",
      microCheck: {
        question:
          "How does 3D DNS grid cell count $N_{\\text{DNS}}$ scale with Reynolds number $Re$, and why does industrial aerodynamics fall back to RANS?",
        options: [
          "$N_{\\text{DNS}} \\sim Re^{9/4}$ (over $10^{15}$ cells at $Re=10^7$), whereas RANS scales as $\\ln Re$",
          "$N_{\\text{DNS}} \\sim Re^{1/2}$, cheaper than RANS at high $Re$",
          "$N_{\\text{DNS}}$ is independent of $Re$",
          "$N_{\\text{DNS}}$ shrinks exponentially as flight speed rises"
        ],
        correctIndex: 0,
        hint: "Look at the slopes on the promoted log-log chart: the red DNS line climbs more than twice as fast as WMLES and vastly faster than green RANS.",
        explanation:
          "Because the Kolmogorov length scale shrinks as $\\eta \\sim Re^{-3/4}$ in 3D, resolving all spatial eddies takes $(L/\\eta)^3 \\sim Re^{9/4}$ cells."
      },
      takeaway:
        "Kolmogorov's dissipation scale shrinks as Re^(−3/4), driving 3D DNS cell counts as Re^(9/4) and forcing aircraft design toward RANS closures.",
      formalization: {
        label: "DNS → WRLES → WMLES → RANS Complexity",
        formula:
          "N_{\\text{DNS}} \\sim Re^{9/4}, \\quad N_{\\text{WRLES}} \\sim Re^{13/7}, \\quad N_{\\text{WMLES}} \\sim Re, \\quad N_{\\text{RANS}} \\sim \\ln Re",
        note:
          "At flight $Re = 10^7$, DNS exceeds $10^{15}$ cells, forcing industrial CFD to replace resolved eddies with RANS closures like Spalart-Allmaras $\\nu_t$ [@pope2000; @ferziger2020].",
        citations: ["pope2000", "ferziger2020"]
      }
    },
    {
      id: "nut-linear-collapse",
      title: "Why Naive L2 Loss Predicts Zero Turbulence",
      bridgePages: [
        {
          id: "bridge-scaling-to-nut",
          kicker: "Concept Bridge",
          title: "From Grid Scaling to Training on Heavy-Tailed νₜ/ν",
          body: "Step 2 proved aircraft design must rely on RANS turbulence closures like dimensionless Spalart-Allmaras eddy viscosity `νₜ/ν` (`ν ≈ 1.5×10⁻⁵ m²/s` in air). Next we train a surrogate with analytical **Stochastic Gradient Descent (`SGD`)** across a blade wake slice (`y ∈ [-1, 1]`, wake core at `y = 0`). The catch: `92%` of points sit near `10⁻⁶` while `8%` in the wake spike up to `10²`! We measure **Relative L₂** (`‖ŷ − y‖₂ / ‖y‖₂`) and **Log-MAE** (in the Inspector: mean error in log-decades) against the **trivial mean null**.",
          callout: "Notice how plain Linear MSE ignores tiny near-zero regions and stalls right near the ~0.9 trivial null baseline.",
          presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 60, useGlobalCamber: false, wallClamp: false },
          visibleLayers: ["nut"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "On the top wake profile (`y ∈ [-1, 1]` from quiet outer flow to the wake core, with shaded red marking unphysical `νₜ < 0`) and bottom **SGD convergence curve** (Relative L₂ vs training **epochs**), train up to `≥ 180` epochs with plain Linear MSE, local stencils only, and no clamp. Confirm the red curve stalls near the trivial mean null (`~0.90` Rel L₂) while spilling into negative `νₜ < 0` anti-friction (a purely neural artifact).",
      tryPrompt:
        "Drag **SGD Epochs** up to `≥ 180` and verify that red `Linear MSE` remains trapped near the `~0.9` trivial mean null.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 60, useGlobalCamber: false, wallClamp: false },
      visibleControls: ["sgdEpochs"],
      visibleLayers: ["nut"],
      focusHandles: ["epochs", "probe"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Train `Analytical SGD Epochs` to `≥ 180` to confirm `Linear MSE` stalls near the null baseline.",
        check: (sim, params) => getEffectiveEpochs(sim as TurbulenceClosureNutSim, params) >= 180,
        progressText: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return `${sgd.epochs}/180 epochs · Linear MSE Rel L₂ = ${sgd.linearRelL2.toFixed(3)} (Null ${sgd.nullRelL2.toFixed(3)})`;
        }
      },
      whyExplanation:
        "With 92% of nodes near zero and 8% carrying massive wake peaks, linear MSE lets rare peak errors drown out gradients elsewhere, trapping predictions near the trivial mean null. Always calibrating metrics against that null baseline exposes broken loss functions immediately.",
      takeaway:
        "Raw linear L2 loss lets rare wake spikes dominate gradients while ignoring 92% of near-zero cells, collapsing to the trivial mean null.",
      formalization: {
        label: "Heavy-Tailed SA νₜ Skew & L₂ Collapse",
        formula:
          "\\frac{\\nu_t}{\\nu} \\in [10^{-6},\\, 10^2], \\qquad \\mathcal{L}_{\\text{MSE}} = \\frac{1}{N}\\sum_i (\\hat{\\nu}_{t,i} - \\nu_{t,i})^2",
        note:
          "With 92% of nodes near $10^{-6}$ and 8% in the wake core, local stencils without upstream camber or log-scaling stall near the trivial mean null [@geotransolver2025].",
        citations: ["geotransolver2025"]
      }
    },
    {
      id: "signedlog1p-global-clamp",
      title: "Fix the Loss: SignedLog1p + Global Camber",
      bridgePages: [
        {
          id: "bridge-collapse-to-fixes",
          kicker: "Concept Bridge",
          title: "Separating Loss Compression, Geometry & Realizability",
          body: "Step 3 exposed two distinct failure modes: heavy-tailed `10⁻⁶..10²` skew and local spatial ambiguity. **SignedLog1p** (`z = sign(νₜ/ν)·ln(1 + |νₜ/ν|/s)`) solves the dynamic-range skew using knee scale `s`; **Global Upstream Camber** tells wake cells where upstream blade turning deflected the shear layer in `y`; and the **Realizability Wall Clamp** (`νₜ ≥ 0`) forbids destabilizing anti-friction.",
          callout: "Each fix targets a separate failure: log compression balances gradients, global camber locates the wake, and clamping keeps physics stable.",
          presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: false, wallClamp: false },
          visibleLayers: ["nut"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Plain squared error (`Linear MSE`) squares the eight-decade span between the `10⁻⁶` outer floor and `10²` wake peaks, drowning out quiet-flow gradients so training collapses near the mean null. **SignedLog1p** (`sign(νₜ/ν)·ln(1 + |νₜ/ν|/s)`) compresses all eight decades to balance gradient updates smoothly. **Global Upstream Camber** tells local wake nodes where blade turning shifted the shear core, and **Realizability Wall Clamp** enforces `νₜ ≥ 0` to stop anti-friction blowup. Toggle both ON at `180` epochs (`Rel L₂ < 0.35`), then answer the check.",
      tryPrompt:
        "Turn **ON** both `Global Upstream Camber` and `Realizability Wall Clamp` to watch green `SignedLog1p` snap onto the wake peak.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: false, wallClamp: false },
      visibleControls: ["useGlobalCamber", "wallClamp", "sgdEpochs"],
      visibleLayers: ["nut"],
      focusHandles: ["epochs", "probe"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Enable BOTH `Global Upstream Camber` and `Realizability Wall Clamp` to collapse `SignedLog1p` error.",
        check: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return Boolean(params.useGlobalCamber) && Boolean(params.wallClamp) && sgd.signedLogRelL2 < 0.35;
        },
        progressText: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return `SignedLog1p Rel L₂ = ${sgd.signedLogRelL2.toFixed(3)} (target < 0.35) · Global=${Boolean(params.useGlobalCamber) ? "On" : "Off"} · Clamp=${Boolean(params.wallClamp) ? "On" : "Off"}`;
        }
      },
      microCheck: {
        question:
          "Under plain Linear MSE, how much larger is the squared gradient weight on a `10²` wake spike compared to a `10⁻⁵` outer-flow node for the same 10% relative error?",
        options: [
          "10× larger",
          "10⁷× larger",
          "10¹⁴× larger (squaring 10⁷ decades of amplitude ratio)",
          "Identical weight across all cells"
        ],
        correctIndex: 2,
        hint: "A factor of 10⁷ in value becomes (10⁷)² when squared in MSE.",
        explanation:
          "Because `10² / 10⁻⁵ = 10⁷` and Linear MSE squares errors (`(0.1 · νₜ)²`), wake spikes receive `(10⁷)² = 10¹⁴` times stronger gradient weight, drowning out quiet outer flow until `SignedLog1p` compresses the range."
      },
      whyExplanation:
        "Compressing eddy viscosity with SignedLog1p gives both 10⁻⁶ wall floors and 10² wake peaks balanced gradient signal. Adding global upstream blade camber breaks local ambiguity in wake position, and clamping νₜ ≥ 0 enforces physical realizability so surrogates never act like destabilizing negative viscosity.",
      takeaway:
        "Combining SignedLog1p target compression, global geometry conditioning, and νₜ ≥ 0 realizability recovers both the 10⁻⁶ wall floor and 10² wake spike.",
      formalization: {
        label: "SignedLog1p Transform & Global Physics Attention",
        formula:
          "z = \\operatorname{sign}(\\nu_t)\\ln\\!\\left(1 + \\frac{|\\nu_t|}{s}\\right), \\qquad \\hat{\\nu}_t = \\max\\!\\big(0,\\, s(e^{|\\hat{z}|}-1)\\operatorname{sign}(\\hat{z})\\big)",
        note:
          "Log-space compression balances gradients across all 8 decades, while global conditioning tokens (`GeoTransolver`, `FLARE`) link upstream camber to wake deflection [@geotransolver2025; @flare2025].",
        citations: ["geotransolver2025", "flare2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab18-q1-les-parseval",
      title: "What Raising LES Cutoff k_c Changes",
      question:
        "In spectral LES filtering u(x) = ū_LES(x) + u'_sgs(x), what happens when you increase cutoff wavenumber k_c from 10 to 56?",
      options: [
        "More energy shifts into the modeled subgrid tail τ_sgs while fewer eddies stay resolved",
        "More turbulent kinetic energy moves into the explicitly resolved blue eddies, reducing reliance on the subgrid model",
        "Total physical kinetic energy doubles because Parseval's identity breaks",
        "DNS cell cost drops automatically down to RANS cost"
      ],
      correctIndex: 1,
      hint: "Watch the fraction of spectrum bars left of k_c (resolved) versus right of k_c (subgrid).",
      explanation:
        "By Parseval's identity, total TKE equals resolved plus subgrid energy. Raising cutoff k_c means finer grid resolution that directly resolves smaller inertial eddies, leaving less energy in the unresolved Smagorinsky subgrid stress τ_sgs.",
      presetPatch: { mode: "les", cutoffKc: 56, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["field", "spectrum"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab18-q2-dns-exponent",
      title: "Scaling of WRLES vs DNS vs RANS",
      question:
        "Why does DNS require over 10¹⁵ cells on a wing at Re = 10⁷, while WRLES (Re^(13/7)), WMLES (Re), and RANS (ln Re) need far fewer?",
      options: [
        "Because RANS deletes all fluid pressure gradients from Navier-Stokes",
        "Because DNS ignores the boundary layer and only refines far-field air",
        "Because DNS resolves down to tiny Kolmogorov eddies η ~ Re^(−3/4) everywhere in 3D, whereas LES/RANS replace small or near-wall eddies with models",
        "Because Re^(9/4) is actually smaller than ln Re at Re = 10⁷"
      ],
      correctIndex: 2,
      hint: "Compare which turbulent eddy scales each method actually puts on the grid versus models mathematically.",
      explanation:
        "DNS computes every eddy down to viscous dissipation scale η ~ Re^(−3/4), requiring (L/η)³ ~ Re^(9/4) cells. WRLES models isotropic tiny eddies, WMLES models the near-wall layer too, and RANS averages out all turbulent fluctuations into closure fields like νₜ.",
      presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 7.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["scaling"],
      hudIndices: [0, 1]
    },
    {
      id: "lab18-q3-null-baseline",
      title: "Checking Against the Trivial Mean Null",
      question:
        "Why is comparing a neural νₜ surrogate's Relative L₂ error against the trivial mean null baseline essential?",
      options: [
        "Because Relative L₂ error is always exactly 0.0 for the mean null",
        "Because neural networks always output values larger than 100",
        "Because the null baseline increases training GPU speed by 10×",
        "Because on heavy-tailed data, a model scoring 0.88 Rel L₂ can look decent superficially yet perform no better than predicting a single constant average"
      ],
      correctIndex: 3,
      hint: "Compare Linear MSE Rel L₂ (~0.88) with Null Rel L₂ (~0.90) in Step 3.",
      explanation:
        "On heavily skewed fields (92% near zero, 8% spike), raw MSE stalls right around the trivial constant-mean score. Benchmarking against the null baseline exposes when a model has collapsed instead of learning real wake physics.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: false },
      visibleLayers: ["nut"],
      hudIndices: [0, 1]
    },
    {
      id: "lab18-q4-signedlog1p",
      title: "Why SignedLog1p Fixes Heavy-Tail Training",
      question:
        "What does transforming dimensionless eddy viscosity via z = sign(νₜ/ν) ln(1 + |νₜ/ν|/s) accomplish during gradient descent?",
      options: [
        "It compresses 8 orders of magnitude smoothly so tiny 10⁻⁶ wall values and large 10² wake spikes receive balanced gradient updates",
        "It clamps all wake spikes strictly down to 1.0",
        "It eliminates the need for upstream geometry features completely",
        "It turns RANS equations into inviscid incompressible potential flow"
      ],
      correctIndex: 0,
      hint: "Compare how a factor-of-2 error at 10⁻⁶ vs 10² looks in linear units versus log units.",
      explanation:
        "In linear MSE, a 10% error at a 10² wake peak creates 10¹⁴ times more squared error than a 10% error at 10⁻⁵ near the wall. SignedLog1p puts relative errors on an even footing across all decades while handling zero cleanly.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["nut"],
      hudIndices: [1, 2]
    },
    {
      id: "lab18-q5-realizability-clamp",
      title: "Physical Meaning of the νₜ ≥ 0 Clamp",
      question:
        "Why must neural surrogates predicting Spalart-Allmaras eddy viscosity enforce the realizability clamp νₜ ≥ 0?",
      options: [
        "Because negative νₜ simply makes the mesh twice as fine automatically",
        "Because negative eddy viscosity acts like anti-friction inside a coupled CFD solver, injecting fake energy and blowing up stability",
        "Because logarithmic functions only exist for numbers above 100",
        "Because wake vortices only spin clockwise when νₜ ≥ 0"
      ],
      correctIndex: 1,
      hint: "Remember what viscosity does to velocity fluctuations: positive dissipates energy, negative amplifies it.",
      explanation:
        "Eddy viscosity models turbulent energy dissipation from resolved flow into smaller scales. If an unclamped neural surrogate feeds negative νₜ back into a RANS momentum solve, the diffusion term reverses sign and triggers explosive anti-diffusive blowup.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: true },
      visibleLayers: ["nut"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "les-filtering-parseval",
      title: "LES Spatial Filtering & Subgrid Reynolds Stress",
      category: "theory",
      formula:
        "\\bar{u}_i(\\mathbf{x}) = \\int G_\\Delta(\\mathbf{x}-\\mathbf{r}) u_i(\\mathbf{r})\\,d\\mathbf{r}, \\qquad \\tau_{ij}^{\\text{sgs}} = \\overline{u_i u_j} - \\bar{u}_i\\bar{u}_j \\approx -2\\nu_{\\text{sgs}}\\bar{S}_{ij}",
      markdown:
        "Sharp spectral filtering at cutoff wavenumber $k_c = \\pi/\\Delta$ partitions kinetic energy cleanly by Parseval's identity between resolved eddies ($k \\le k_c$) and unresolved subgrid fluctuations ($k > k_c$) [@pope2000; @ferziger2020]. Smagorinsky's closure models dissipative transfer via $\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$.",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "turbulence-hierarchy",
      title: "DNS, WRLES, WMLES & RANS Computational Complexity",
      category: "systems",
      formula:
        "N_{\\text{DNS}} \\sim Re^{9/4}, \\quad N_{\\text{WRLES}} \\sim Re^{13/7}, \\quad N_{\\text{WMLES}} \\sim Re, \\quad N_{\\text{RANS}} \\sim \\ln Re",
      markdown:
        "Near solid walls, viscous streaks shrink with $y^+ \\sim 1$, driving $Re^{13/7}$ scaling in wall-resolved LES [@pope2000]. Wall-modeled LES and RANS replace near-wall eddies with equilibrium or transport closures ($k\\text{-}\\omega$, Spalart-Allmaras) at dramatically lower grid cost [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "signedlog1p-surrogates",
      title: "Log-Space Loss & Global Conditioning for SA νₜ Surrogates",
      category: "architecture",
      formula:
        "z = \\operatorname{sign}(\\nu_t)\\ln\\!\\left(1 + \\frac{|\\nu_t|}{s}\\right), \\qquad \\hat{\\nu}_t = \\max\\!\\big(0,\\, s(e^{|\\hat{z}|}-1)\\operatorname{sign}(\\hat{z})\\big)",
      markdown:
        "When 92% of mesh nodes carry $\\nu_t \\approx 10^{-6}$ and 8% carry wake spikes of $10^2$, raw $L_2$ regression minimizes variance by collapsing to the mean null. `SignedLog1p` equalizes gradient magnitudes across all 8 decades, while global attention tokens (`GeoTransolver`, `FLARE`) couple upstream blade camber to downstream wake deflection [@geotransolver2025; @flare2025].",
      citations: ["geotransolver2025", "flare2025"]
    }
  ],
  initSim: (params) => ({
    probeXFrac: 0.45,
    probeYFrac: 0.52,
    kcOverride: null,
    reOverride: null,
    epochsOverride: null,
    lastParamKc: Number(params.cutoffKc ?? 18),
    lastParamRe: Number(params.reynoldsExp ?? 6.0),
    lastParamEpochs: Number(params.sgdEpochs ?? 180),
    lastLesKey: "",
    cachedLes: null,
    lastSgdKey: "",
    cachedSgd: null
  }),
  resetSim: (sim, params) => {
    sim.probeXFrac = 0.45;
    sim.probeYFrac = 0.52;
    sim.kcOverride = null;
    sim.reOverride = null;
    sim.epochsOverride = null;
    sim.lastParamKc = Number(params.cutoffKc ?? 18);
    sim.lastParamRe = Number(params.reynoldsExp ?? 6.0);
    sim.lastParamEpochs = Number(params.sgdEpochs ?? 180);
    sim.lastLesKey = "";
    sim.cachedLes = null;
    sim.lastSgdKey = "";
    sim.cachedSgd = null;
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "les");
    if (mode === "les") {
      const les = getLesResult(sim, params);
      return [
        { label: "Cutoff kc", value: `${les.cutoffKc}/128`, tone: "blue" },
        { label: "Resolved TKE", value: `${(les.resolvedFraction * 100).toFixed(1)}%`, tone: "green" },
        { label: "SGS Stress τ_sgs", value: `${les.tauSubgrid.toFixed(2)} Pa`, tone: "orange" },
        { label: "Smagorinsky ν_sgs", value: les.smagorinskyNut.toExponential(1), tone: "purple" }
      ];
    }

    const sgd = getSgdResult(sim, params);
    return [
      { label: "Null Rel L₂", value: sgd.nullRelL2.toFixed(3), tone: "ink" },
      { label: "Linear MSE L₂", value: sgd.linearRelL2.toFixed(3), tone: "red" },
      { label: "SignedLog1p L₂", value: sgd.signedLogRelL2.toFixed(3), tone: "green" },
      { label: "Neg Preds (Lin)", value: `${(sgd.negativePredFrac * 100).toFixed(0)}%`, tone: "amber" }
    ];
  },
  getHandles: (safe, state) => {
    const outer = insetSafe(safe, safe.w < 460 ? 8 : 16);
    const { topBox, botBox } = splitPanels(outer);
    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const botInner = innerFromPanel(botBox, outer.fullW, outer.fullH);
    const mode = String(state.params.mode ?? "les");

    if (mode === "les") {
      const showScalingOnly =
        hasLayer(state, "scaling") && !hasLayer(state, "field") && !hasLayer(state, "spectrum");
      if (showScalingOnly) {
        const sInner = innerFromPanel(outer, outer.fullW, outer.fullH);
        state.sim._scalingInner = { x: sInner.x, y: sInner.y, w: sInner.w, h: sInner.h };
        const reExp = getEffectiveReExp(state.sim, state.params);
        const padL = sInner.w < 360 ? 40 : 52;
        const padR = sInner.w < 360 ? 14 : 24;
        const pw = Math.max(40, sInner.w - padL - padR);
        const rx = sInner.x + padL + ((clamp(reExp, 4.5, 8.0) - 4.0) / 4.0) * pw;
        return [
          {
            id: "reynolds",
            x: clamp(rx, sInner.x + padL + 6, sInner.x + padL + pw - 6),
            y: sInner.y + Math.max(54, sInner.h * 0.68),
            radius: 9,
            label: `Re = 10^${reExp.toFixed(1)}`
          }
        ];
      }

      const kc = getEffectiveKc(state.sim, state.params);
      const padL = botInner.w < 360 ? 34 : 42;
      const padR = botInner.w < 360 ? 10 : 16;
      const pw = Math.max(30, botInner.w - padL - padR);
      const logKMax = Math.log10(128);
      const kcX = botInner.x + padL + (Math.log10(kc) / logKMax) * pw;
      const topPadL = topInner.w < 360 ? 28 : 38;
      const topPadR = topInner.w < 360 ? 10 : 16;
      const probeX = topInner.x + topPadL + state.sim.probeXFrac * Math.max(30, topInner.w - topPadL - topPadR);

      const lesHandles: DragHandle[] = [
        {
          id: "probe",
          x: clamp(probeX, topInner.x + topPadL, topInner.x + topInner.w - topPadR),
          y: topInner.y + Math.max(28, topInner.h * 0.58),
          radius: 8,
          label: "Velocity Probe"
        },
        {
          id: "kc",
          x: clamp(kcX, botInner.x + padL + 6, botInner.x + padL + pw - 6),
          y: botInner.y + Math.max(28, botInner.h * 0.58),
          radius: 8,
          label: `Cutoff kc=${kc}`
        }
      ];
      return state.mode === "guided"
        ? lesHandles.filter((h) => isHandleFocused(state, h.id))
        : lesHandles;
    }

    const epochs = getEffectiveEpochs(state.sim, state.params);
    const padL = topInner.w < 360 ? 36 : 46;
    const padR = topInner.w < 360 ? 10 : 16;
    const pw = Math.max(30, topInner.w - padL - padR);
    const probeX = topInner.x + padL + state.sim.probeYFrac * pw;
    const epPw = Math.max(30, botInner.w - padL - padR);
    const epX = botInner.x + padL + ((epochs - 10) / 290) * epPw;

    const nutHandles: DragHandle[] = [
      {
        id: "probe",
        x: clamp(probeX, topInner.x + padL + 8, topInner.x + padL + pw - 8),
        y: topInner.y + Math.max(28, topInner.h * 0.58),
        radius: 8,
        label: `y=${(-1 + 2 * state.sim.probeYFrac).toFixed(2)}`
      },
      {
        id: "epochs",
        x: clamp(epX, botInner.x + padL + 8, botInner.x + padL + epPw - 8),
        y: botInner.y + Math.max(28, botInner.h * 0.58),
        radius: 8,
        label: `${epochs} Epochs`
      }
    ];
    return state.mode === "guided"
      ? nutHandles.filter((h) => isHandleFocused(state, h.id))
      : nutHandles;
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, ctx.safe.w < 460 ? 8 : 16);
    const { topBox, botBox } = splitPanels(outer);
    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const botInner = innerFromPanel(botBox, outer.fullW, outer.fullH);
    const mode = String(ctx.params.mode ?? "les");

    if (mode === "les") {
      if (handleId === "reynolds") {
        const sInner = sim._scalingInner ?? innerFromPanel(outer, outer.fullW, outer.fullH);
        const padL = sInner.w < 360 ? 40 : 52;
        const padR = sInner.w < 360 ? 14 : 24;
        const pw = Math.max(40, sInner.w - padL - padR);
        const frac = clamp((ctx.x - (sInner.x + padL)) / pw, 0, 1);
        sim.reOverride = clamp(Math.round((4.0 + frac * 4.0) * 10) / 10, 4.5, 8.0);
        return;
      }
      if (handleId === "probe") {
        const topPadL = topInner.w < 360 ? 28 : 38;
        const topPadR = topInner.w < 360 ? 10 : 16;
        sim.probeXFrac = clamp((ctx.x - (topInner.x + topPadL)) / Math.max(30, topInner.w - topPadL - topPadR), 0.04, 0.96);
        return;
      }
      if (handleId === "kc") {
        const padL = botInner.w < 360 ? 34 : 42;
        const padR = botInner.w < 360 ? 10 : 16;
        const pw = Math.max(30, botInner.w - padL - padR);
        const frac = clamp((ctx.x - (botInner.x + padL)) / pw, 0.04, 1);
        sim.kcOverride = clamp(Math.round(Math.pow(10, frac * Math.log10(128))), 2, 128);
        return;
      }
    }

    if (handleId === "probe") {
      const padL = topInner.w < 360 ? 36 : 46;
      const padR = topInner.w < 360 ? 10 : 16;
      const pw = Math.max(30, topInner.w - padL - padR);
      sim.probeYFrac = clamp((ctx.x - (topInner.x + padL)) / pw, 0.04, 0.96);
      return;
    }
    if (handleId === "epochs") {
      const padL = botInner.w < 360 ? 36 : 46;
      const padR = botInner.w < 360 ? 10 : 16;
      const pw = Math.max(30, botInner.w - padL - padR);
      const frac = clamp((ctx.x - (botInner.x + padL)) / pw, 0, 1);
      sim.epochsOverride = clamp(Math.round(10 + frac * 290), 10, 300);
    }
  },
  draw: (ctx, safe, state) => {
    const outer = insetSafe(safe, safe.w < 460 ? 8 : 16);
    const { topBox, botBox } = splitPanels(outer);
    const mode = String(state.params.mode ?? "les");
    const handles = lab18TurbulenceClosureNut.getHandles!(safe, state);

    if (mode === "les") {
      const showScalingOnly =
        hasLayer(state, "scaling") && !hasLayer(state, "field") && !hasLayer(state, "spectrum");

      if (showScalingOnly) {
        const reExp = getEffectiveReExp(state.sim, state.params);
        const scaling = computeTurbGridScaling(Math.pow(10, reExp));
        const sInner = drawPanelFrame(
          ctx,
          outer.x,
          outer.y,
          outer.w,
          outer.h,
          "Turbulence Grid-Scaling Wall: DNS → WRLES → WMLES → RANS",
          `Re = 10^${reExp.toFixed(1)} · DNS = ${formatSci(scaling.dns)} · RANS = ${formatSci(scaling.rans)}`,
          PALETTE.red
        );
        state.sim._scalingInner = { x: sInner.x, y: sInner.y, w: sInner.w, h: sInner.h };

        ctx.save();
        ctx.beginPath();
        ctx.rect(sInner.x, sInner.y, sInner.w, sInner.h);
        ctx.clip();

        const series: {
          label: string;
          slope: string;
          color: string;
          val: number;
          sel: (pt: (typeof scaling.curve)[number]) => number;
        }[] = [
          { label: "DNS", slope: "Re^(9/4)", color: PALETTE.red, val: scaling.dns, sel: (p) => p.dns },
          { label: "WRLES", slope: "Re^(13/7)", color: PALETTE.orange, val: scaling.wrles, sel: (p) => p.wrles },
          { label: "WMLES", slope: "Re", color: PALETTE.blue, val: scaling.wmles, sel: (p) => p.wmles },
          { label: "RANS", slope: "ln(Re)", color: PALETTE.green, val: scaling.rans, sel: (p) => p.rans }
        ];

        const pillFont = sInner.w < 420 || sInner.h < 240
          ? '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace'
          : '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        const pillH = drawPillRow(
          ctx,
          series.map((s) => ({
            text: `${s.label} (${s.slope}): ${formatSci(s.val)}`,
            color: s.color,
            border: `${s.color}55`
          })),
          sInner.x + 4,
          sInner.y + 10,
          Math.max(40, sInner.w - 8),
          {
            align: "left",
            font: pillFont,
            rowH: 19,
            padX: 5,
            padY: 2
          }
        );

        const padL = sInner.w < 360 ? 38 : 52;
        const padR = sInner.w < 360 ? 12 : 24;
        const padT = Math.max(22, pillH + 6);
        const padB = 24;
        const pw = Math.max(40, sInner.w - padL - padR);
        const ph = Math.max(40, sInner.h - padT - padB);
        const xOfRe = (r: number) => sInner.x + padL + ((clamp(Math.log10(r), 4, 8) - 4) / 4) * pw;
        const yOfCells = (n: number) => {
          const ln = clamp(Math.log10(Math.max(1e4, n)), 4, 18);
          return sInner.y + padT + (1 - (ln - 4) / 14) * ph;
        };

        // Horizontal log-grid lines
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.font = "500 9.5px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        for (const expCells of [4, 8, 12, 16]) {
          const gy = yOfCells(Math.pow(10, expCells));
          ctx.beginPath();
          ctx.moveTo(sInner.x + padL, gy);
          ctx.lineTo(sInner.x + padL + pw, gy);
          ctx.stroke();
          ctx.fillText(`10^${expCells}`, sInner.x + padL - 5, gy + 3);
        }

        for (const s of series) {
          ctx.beginPath();
          scaling.curve.forEach((pt, idx) => {
            const px = xOfRe(pt.reynolds);
            const py = yOfCells(s.sel(pt));
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.strokeStyle = s.color;
          ctx.lineWidth = 2.6;
          ctx.stroke();
        }

        // Live vertical Re cursor line
        const curX = xOfRe(scaling.reynolds);
        ctx.strokeStyle = PALETTE.slate;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(curX, sInner.y + padT);
        ctx.lineTo(curX, sInner.y + padT + ph);
        ctx.stroke();
        ctx.setLineDash([]);

        series.forEach((s) => {
          const dy = yOfCells(s.val);
          ctx.beginPath();
          ctx.arc(curX, dy, 5, 0, Math.PI * 2);
          ctx.fillStyle = s.color;
          ctx.fill();
          ctx.strokeStyle = PALETTE.white;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        });

        ctx.font = "500 9.5px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        for (const e of [4, 5, 6, 7, 8]) {
          ctx.fillText(sInner.w < 360 ? `10^${e}` : `Re=10^${e}`, xOfRe(Math.pow(10, e)), sInner.y + sInner.h - 6);
        }

        ctx.restore();

        for (const h of handles) {
          drawDragHandle(ctx, h, {
            hovered: state.hoveredHandle === h.id,
            active: state.activeHandle === h.id,
            accent: PALETTE.red,
            bounds: sInner,
            labelOffsetY: -18
          });
        }
        return;
      }

      const les = getLesResult(state.sim, state.params);

      // TOP PANEL: 128-mode DNS u(x) vs Resolved LES u_bar(x) + Subgrid u'_sgs
      const topInner = drawPanelFrame(
        ctx,
        topBox.x,
        topBox.y,
        topBox.w,
        topBox.h,
        "128-Mode Velocity Field u(x) = ū_LES(x) + u'_sgs(x)",
        `kc=${les.cutoffKc} · Resolved=${(les.resolvedFraction * 100).toFixed(1)}% · τ_sgs=${les.tauSubgrid.toFixed(2)} Pa`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
      ctx.clip();

      const pJ = clamp(Math.round(state.sim.probeXFrac * (les.nGrid - 1)), 0, les.nGrid - 1);
      const topPillH = drawPillRow(
        ctx,
        [
          { text: "Full 128-Mode u(x)", color: PALETTE.slate, border: PALETTE.line },
          {
            text: `ū_LES=${les.uResolved[pJ].toFixed(2)} · u'_sgs=${les.uSubgrid[pJ].toFixed(2)}`,
            color: PALETTE.blue,
            border: `${PALETTE.blue}55`
          }
        ],
        topInner.x + 2,
        topInner.y + 10,
        Math.max(40, topInner.w - 4),
        {
          align: "left",
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          rowH: 19,
          padX: 5,
          padY: 2
        }
      );

      const padL = topInner.w < 360 ? 28 : 38;
      const padR = topInner.w < 360 ? 10 : 16;
      const padT = Math.max(22, topPillH + 4);
      const padB = 14;
      const pw = Math.max(30, topInner.w - padL - padR);
      const ph = Math.max(24, topInner.h - padT - padB);
      const xOfJ = (j: number) => topInner.x + padL + (j / (les.nGrid - 1)) * pw;

      const uMean = 12.0;
      let maxAbs = 0;
      for (let j = 0; j < les.nGrid; j++) {
        maxAbs = Math.max(
          maxAbs,
          Math.abs(les.uTotal[j] - uMean),
          Math.abs(les.uResolved[j] - uMean)
        );
      }
      const halfRange = Math.max(2.8, maxAbs * 1.12);
      const yOfU = (u: number) =>
        topInner.y + padT + (0.5 - clamp((u - uMean) / (2 * halfRange), -0.48, 0.48)) * ph;

      // Mean line
      const yMean = yOfU(uMean);
      ctx.strokeStyle = PALETTE.line;
      ctx.beginPath();
      ctx.moveTo(topInner.x + padL, yMean);
      ctx.lineTo(topInner.x + padL + pw, yMean);
      ctx.stroke();

      // Full 128-mode DNS signal (light slate)
      ctx.beginPath();
      for (let j = 0; j < les.nGrid; j += 2) {
        const px = xOfJ(j);
        const py = yOfU(les.uTotal[j]);
        if (j === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = "rgba(100, 116, 139, 0.48)";
      ctx.lineWidth = 1.3;
      ctx.stroke();

      // Filtered resolved LES signal (bold blue)
      ctx.beginPath();
      for (let j = 0; j < les.nGrid; j += 2) {
        const px = xOfJ(j);
        const py = yOfU(les.uResolved[j]);
        if (j === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Probe cursor readout
      const px = xOfJ(pJ);
      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, topInner.y + padT);
      ctx.lineTo(px, topInner.y + padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      // Explicit top / mean / bottom y-ticks on u(x)
      ctx.font = "500 8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const yTopU = yOfU(uMean + halfRange * 0.96);
      const yBotU = yOfU(uMean - halfRange * 0.96);
      ctx.fillText(uMean.toFixed(1), topInner.x + padL - 4, yMean);
      if (yMean - yTopU >= 18) {
        ctx.fillText((uMean + halfRange).toFixed(1), topInner.x + padL - 4, yTopU);
      }
      if (yBotU - yMean >= 18) {
        ctx.fillText((uMean - halfRange).toFixed(1), topInner.x + padL - 4, yBotU);
      }
      ctx.restore();

      // BOTTOM PANEL: 128-mode K41 spectrum E(k) with draggable kc
      const botInner = drawPanelFrame(
        ctx,
        botBox.x,
        botBox.y,
        botBox.w,
        botBox.h,
        "128-Mode Energy Spectrum E(k): Resolved vs Subgrid Stress",
        `Parseval k_tot = ${les.tkeTotal.toFixed(2)} = ${les.tkeResolved.toFixed(2)} + ${les.tkeSubgrid.toFixed(2)}`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const bPadL = botInner.w < 360 ? 34 : 42;
      const bPadR = botInner.w < 360 ? 10 : 16;
      const bPillH = drawPillRow(
        ctx,
        [
          { text: "Resolved LES", color: PALETTE.blue, border: `${PALETTE.blue}55` },
          { text: "Subgrid SGS", color: PALETTE.orange, border: `${PALETTE.orange}55` }
        ],
        botInner.x + bPadL,
        botInner.y + 10,
        Math.max(40, botInner.w - bPadL - bPadR),
        {
          align: "left",
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          rowH: 19,
          padX: 6,
          padY: 2
        }
      );

      const bPadT = Math.max(22, bPillH + 4);
      const bPadB = 18;
      const bpw = Math.max(30, botInner.w - bPadL - bPadR);
      const bph = Math.max(24, botInner.h - bPadT - bPadB);
      const logKMax = Math.log10(128);
      const xOfK = (k: number) => botInner.x + bPadL + (Math.log10(k) / logKMax) * bpw;
      const yOfE = (e: number) => {
        const le = clamp(Math.log10(Math.max(1e-6, e)), -5.5, 0.5);
        return botInner.y + bPadT + (1 - (le + 5.5) / 6.0) * bph;
      };

      // Y-axis ticks for E(k)
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.font = "500 8.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const [expVal, lbl] of [
        [0, "10⁰"],
        [-2, "10⁻²"],
        [-4, "10⁻⁴"]
      ] as [number, string][]) {
        const gy = yOfE(Math.pow(10, expVal));
        ctx.beginPath();
        ctx.moveTo(botInner.x + bPadL, gy);
        ctx.lineTo(botInner.x + bPadL + bpw, gy);
        ctx.stroke();
        ctx.fillText(lbl, botInner.x + bPadL - 4, gy);
      }

      const kcX = xOfK(les.cutoffKc);
      // Shaded resolved vs subgrid zones
      ctx.fillStyle = "rgba(42, 120, 214, 0.09)";
      ctx.fillRect(botInner.x + bPadL, botInner.y + bPadT, kcX - (botInner.x + bPadL), bph);
      ctx.fillStyle = "rgba(235, 104, 52, 0.11)";
      ctx.fillRect(kcX, botInner.y + bPadT, botInner.x + bPadL + bpw - kcX, bph);

      // K41 -5/3 slope reference
      ctx.strokeStyle = PALETTE.mute;
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(xOfK(1), yOfE(1.6));
      ctx.lineTo(xOfK(128), yOfE(1.6 * Math.pow(128, -5 / 3)));
      ctx.stroke();
      ctx.setLineDash([]);

      // Actual 128-mode energy curve
      ctx.beginPath();
      for (let m = 0; m < les.nModes; m++) {
        const pxk = xOfK(les.kModes[m]);
        const pye = yOfE(les.energyK[m]);
        if (m === 0) ctx.moveTo(pxk, pye);
        else ctx.lineTo(pxk, pye);
      }
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Cutoff vertical line
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(kcX, botInner.y + bPadT);
      ctx.lineTo(kcX, botInner.y + bPadT + bph);
      ctx.stroke();

      ctx.font = "500 9px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      for (const kv of [1, 4, 16, 64, 128]) {
        ctx.textAlign = kv === 1 ? "left" : kv === 128 ? "right" : "center";
        ctx.fillText(`k=${kv}`, xOfK(kv), botInner.y + botInner.h - 4);
      }
      ctx.restore();

      for (const h of handles) {
        const hBounds = h.id === "kc" ? botInner : topInner;
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "kc" ? PALETTE.orange : PALETTE.purple,
          bounds: hBounds
        });
      }
      return;
    }

    // ========================================================================
    // SA νₜ ANALYTICAL-GRADIENT SGD COMPARISON
    // ========================================================================
    const sgd = getSgdResult(state.sim, state.params);

    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      "Heavy-Tailed Spalart-Allmaras νₜ/ν Wake Profile (10⁻⁶ to 10²)",
      `${humanizeCanvasLabel("nut_sgd")} · Lin L₂=${sgd.linearRelL2.toFixed(2)} · SLog L₂=${sgd.signedLogRelL2.toFixed(2)}`,
      PALETTE.green
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    const pIdx = clamp(Math.round(state.sim.probeYFrac * (sgd.sliceY.length - 1)), 0, sgd.sliceY.length - 1);
    const padL = topInner.w < 360 ? 36 : 46;
    const padR = topInner.w < 360 ? 10 : 16;
    const topNutPillH = drawPillRow(
      ctx,
      [
        { text: "True SA νₜ/ν", color: PALETTE.ink, border: PALETTE.line },
        {
          text: `True=${sgd.sliceTrue[pIdx].toExponential(1)} · SLog=${sgd.sliceSignedLogPred[pIdx].toExponential(1)}`,
          color: PALETTE.green,
          border: `${PALETTE.green}55`
        }
      ],
      topInner.x + 2,
      topInner.y + 10,
      Math.max(40, topInner.w - 4),
      {
        align: "left",
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        rowH: 19,
        padX: 5,
        padY: 2
      }
    );

    const padT = Math.max(22, topNutPillH + 4);
    const padB = 18;
    const pw = Math.max(30, topInner.w - padL - padR);
    const ph = Math.max(24, topInner.h - padT - padB);
    const xOfY = (yn: number) => topInner.x + padL + ((clamp(yn, -1, 1) + 1) * 0.5) * pw;

    const maxNut = Math.max(40, ...sgd.sliceTrue, ...sgd.sliceLinearPred, ...sgd.sliceSignedLogPred) * 1.12;
    const minNut = Math.min(-Math.max(12, maxNut * 0.22), ...sgd.sliceLinearPred, ...sgd.sliceSignedLogPred) * 1.05;
    const yOfVal = (v: number) =>
      topInner.y + padT + (1 - clamp((v - minNut) / Math.max(1e-6, maxNut - minNut), 0, 1)) * ph;

    // Zero line (showing negative overshoots below)
    const yZero = yOfVal(0);
    ctx.fillStyle = "rgba(227, 73, 72, 0.08)";
    ctx.fillRect(topInner.x + padL, yZero, pw, topInner.y + padT + ph - yZero);
    ctx.strokeStyle = PALETTE.mute;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(topInner.x + padL, yZero);
    ctx.lineTo(topInner.x + padL + pw, yZero);
    ctx.stroke();
    ctx.setLineDash([]);

    const plotCurve = (vals: number[], color: string, width: number, dash?: number[]) => {
      ctx.save();
      ctx.beginPath();
      for (let i = 0; i < sgd.sliceY.length; i++) {
        const px = xOfY(sgd.sliceY[i]);
        const py = yOfVal(vals[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.stroke();
      ctx.restore();
    };

    plotCurve(sgd.sliceTrue, PALETTE.ink, 2.5);
    plotCurve(sgd.sliceLinearPred, PALETTE.red, 2.1, [5, 3]);
    plotCurve(sgd.sliceSignedLogPred, PALETTE.green, 2.3);

    const probeY = -1 + 2 * state.sim.probeYFrac;
    const probePx = xOfY(probeY);
    ctx.strokeStyle = PALETTE.purple;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(probePx, topInner.y + padT);
    ctx.lineTo(probePx, topInner.y + padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    // Axis ticks for wake slice y in [-1, 1] and top / zero / bottom νₜ ticks
    ctx.font = "500 8.5px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTopNut = yOfVal(maxNut);
    const yBotNut = yOfVal(minNut);
    ctx.fillText(`${Math.round(maxNut)}`, topInner.x + padL - 4, yTopNut);
    if (yZero - yTopNut >= 18 && yBotNut - yZero >= 18) {
      ctx.fillText("0", topInner.x + padL - 4, yZero);
    }
    if (yBotNut - yTopNut >= 18) {
      ctx.fillText(`${Math.round(minNut)}`, topInner.x + padL - 4, yBotNut);
    }
    ctx.textBaseline = "alphabetic";
    ctx.textAlign = "center";
    ctx.fillText("y=-1", xOfY(-1) + 8, topInner.y + topInner.h - 4);
    ctx.fillText("y=0 (wake)", xOfY(0), topInner.y + topInner.h - 4);
    ctx.fillText("y=+1", xOfY(1) - 8, topInner.y + topInner.h - 4);
    ctx.restore();

    // BOTTOM PANEL: Live SGD Convergence Curve (Rel L2 vs Epoch)
    const botInner = drawPanelFrame(
      ctx,
      botBox.x,
      botBox.y,
      botBox.w,
      botBox.h,
      "Live Analytical-Gradient SGD Convergence (Relative L₂ vs Epoch)",
      `Mean Null = ${sgd.nullRelL2.toFixed(3)} · ${sgd.epochs} Epochs`,
      PALETTE.purple
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
    ctx.clip();

    const bpL = botInner.w < 360 ? 36 : 46;
    const bpR = botInner.w < 360 ? 10 : 16;
    const botPillH = drawPillRow(
      ctx,
      [
        { text: `Null (${sgd.nullRelL2.toFixed(2)})`, color: PALETTE.slate, border: PALETTE.line },
        { text: "Linear MSE", color: PALETTE.red, border: `${PALETTE.red}55` },
        { text: "SignedLog1p", color: PALETTE.green, border: `${PALETTE.green}55` }
      ],
      botInner.x + bpL,
      botInner.y + 10,
      Math.max(40, botInner.w - bpL - bpR),
      {
        align: "left",
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
        rowH: 19,
        padX: 5,
        padY: 2
      }
    );

    const bpT = Math.max(22, botPillH + 4);
    const bpB = 18;
    const bpw = Math.max(30, botInner.w - bpL - bpR);
    const bph = Math.max(24, botInner.h - bpT - bpB);
    const xOfEp = (ep: number) => botInner.x + bpL + (clamp(ep, 1, sgd.epochs) / sgd.epochs) * bpw;
    const yOfErr = (err: number) => botInner.y + bpT + (1 - clamp(err, 0, 1.1) / 1.1) * bph;

    // Trivial null reference line
    const yNull = yOfErr(sgd.nullRelL2);
    ctx.strokeStyle = PALETTE.slate;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(botInner.x + bpL, yNull);
    ctx.lineTo(botInner.x + bpL + bpw, yNull);
    ctx.stroke();
    ctx.setLineDash([]);

    // Linear MSE loss trajectory
    ctx.beginPath();
    sgd.epochHistory.forEach((pt, i) => {
      const px = xOfEp(pt.epoch);
      const py = yOfErr(pt.linearRelL2);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = PALETTE.red;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // SignedLog1p loss trajectory
    ctx.beginPath();
    sgd.epochHistory.forEach((pt, i) => {
      const px = xOfEp(pt.epoch);
      const py = yOfErr(pt.signedLogRelL2);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = PALETTE.green;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    ctx.font = "500 9px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "right";
    for (const ev of [0, 0.5, 1.0]) {
      ctx.fillText(ev.toFixed(1), botInner.x + bpL - 4, yOfErr(ev) + 3);
    }
    ctx.restore();

    for (const h of handles) {
      const hBounds = h.id === "epochs" ? botInner : topInner;
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "epochs" ? PALETTE.green : PALETTE.purple,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab18Inspector
};
