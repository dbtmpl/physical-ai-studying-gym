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
  hasLayer,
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
  const topH = Math.floor((outer.h - 12) * 0.54);
  const botY = outer.y + topH + 12;
  const botH = outer.h - topH - 12;
  return {
    topBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
    botBox: { x: outer.x, y: botY, w: outer.w, h: botH }
  };
}

function innerFromPanel(box: { x: number; y: number; w: number; h: number }, fullW: number, fullH: number): SafeRect {
  const pad = 12;
  const ix = box.x + pad;
  const iy = box.y + 36;
  const iw = Math.max(40, box.w - pad * 2);
  const ih = Math.max(40, box.h - 36 - pad);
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

  // Mode B Inspector: Analytical SGD Metrics Comparison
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
        const barW = clamp(val / 1.05, 0.02, 1) * 145;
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
      id: "intro-1-les-split",
      kicker: "Turbulence Physics",
      title: "Splitting Big Eddies From Tiny Swirls (LES Filtering)",
      body: "Turbulent air behind a wing swirls at scales spanning huge wingtip vortices down to millimeter eddies. Large-Eddy Simulation (LES) passes a spatial filter at cutoff wavenumber k_c across velocity u(x): smooth large waves (k ≤ k_c, blue curve) are computed directly on the grid, while tiny fast wiggles (k > k_c, orange tail u'_sgs) are replaced by an eddy-viscosity model (Smagorinsky ν_sgs). By Parseval's identity, total turbulent kinetic energy (TKE) splits cleanly between resolved and subgrid parts.",
      callout: "Moving cutoff k_c right shifts more turbulent energy from the orange modeled tail into the blue resolved field.",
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
      id: "intro-2-scaling",
      kicker: "Compute Hierarchy",
      title: "Why Full-Wing DNS Is Impossible (The Re^(9/4) Wall)",
      body: "Why not resolve all eddies directly (Direct Numerical Simulation, DNS)? As Reynolds number Re grows, the smallest viscous eddy (Kolmogorov scale η) shrinks as Re^(−3/4), so 3D cell count climbs as (L/η)³ ~ Re^(9/4): over 10¹⁵ cells at flight Re = 10⁷! Wall-Resolved LES (WRLES, Re^(13/7)) and Wall-Modeled LES (WMLES, Re) reduce cost, while industrial RANS (Reynolds-Averaged Navier-Stokes, ~ln Re) keeps wing meshes practical by modeling all turbulent fluctuations with closures like Spalart-Allmaras νₜ.",
      callout: "Compare steep red DNS climbing past 10¹⁵ cells against flat green RANS along flight Reynolds numbers.",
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
      id: "intro-3-nut-skew",
      kicker: "Closure Modeling",
      title: "Heavy-Tailed Eddy Viscosity νₜ and L2 Collapse",
      body: "Industrial RANS models predict eddy viscosity νₜ, yet its distribution is brutally skewed: roughly 92% of mesh nodes sit in quiet air near 10⁻⁶ m²/s while narrow turbulent wakes (8% of nodes) spike 100× to 1,000× higher. When a neural surrogate minimizes plain Linear MSE (L2 loss), giant wake spikes dominate gradients and near-zero values get ignored, trapping error near the trivial mean null baseline (just predicting the average everywhere!).",
      callout: "Red Linear MSE stalls close to the gray trivial mean null, and even outputs unphysical negative νₜ values.",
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
      id: "intro-4-signedlog",
      kicker: "Loss & Geometry Fix",
      title: "Rescuing νₜ With SignedLog1p, Camber, and Clamping",
      body: "Three targeted fixes break the collapse: SignedLog1p compresses targets via sign(νₜ)·ln(1 + |νₜ|/s) so tiny 10⁻⁶ wall floors and massive 10² wake peaks contribute balanced gradients; Global Upstream Camber links blade turning upstream to where the downstream wake deflects; and the Realizability Wall Clamp enforces νₜ ≥ 0 physically (since negative eddy viscosity destroys stability like anti-friction). Relative L₂ error measures ‖ŷ − y‖₂ / ‖y‖₂.",
      callout: "With SignedLog1p, global camber, and νₜ ≥ 0 enabled, the green curve locks onto both wall floor and wake peak.",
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
        "Start in Large-Eddy Simulation (LES) where a sharp filter at cutoff wavenumber k_c splits velocity u(x) = ū_LES(x) + u'_sgs(x) across 128 Fourier modes. Blue modes below k_c are solved explicitly; orange modes above k_c are unresolved subgrid stress τ_sgs modeled via Smagorinsky ν_sgs. By Parseval's identity, total turbulent kinetic energy (TKE) splits cleanly across k_c. Raise k_c ≥ 48 so resolved TKE exceeds 90%.",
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
      body:
        "Step 1 showed finer cutoffs capture more turbulence, so why not resolve every eddy down to zero modeled stress? That is DNS (Direct Numerical Simulation), where Kolmogorov's smallest viscous eddy shrinks as η ~ Re^(−3/4), blowing 3D cell count up as (L/η)³ ~ Re^(9/4). Compare four fidelity tiers on this log-log plot: DNS (red), Wall-Resolved LES (orange), Wall-Modeled LES (blue), and RANS (green). Sweep Re ≥ 10^7.0 to hit the DNS wall.",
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
          "Because the Kolmogorov length scale shrinks as $\\eta \\sim Re^{-3/4}$ in 3D, resolving all spatial eddies takes $(L/\\eta)^3 \\sim Re^{9/4}$ cells [@pope2000]."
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
          title: "From Grid Scaling to Training on Heavy-Tailed Eddy Viscosity",
          body: "Step 2 proved aircraft design must rely on RANS turbulence closures like Spalart-Allmaras eddy viscosity νₜ. Next we train a real surrogate with analytical SGD to predict νₜ across a blade wake profile. The catch: 92% of points sit near 10⁻⁶ m²/s while 8% in the wake spike 100× to 1,000× higher! We judge accuracy with relative L₂ error (‖ŷ − y‖₂ / ‖y‖₂) compared against the trivial mean null baseline (predicting one constant average everywhere).",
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
        "On this cross-wake eddy-viscosity profile chart (quiet `10⁻⁶` outer flow flanking a narrow turbulent wake core), train Analytical SGD up to ≥ 180 epochs with plain Linear MSE, local stencils only, and no realizability clamp. Confirm the red curve stalls near the trivial mean null (~0.90 Rel L₂), and notice negative `νₜ < 0` predictions: a **purely unphysical neural artifact** (real turbulent mixing only diffuses momentum; negative viscosity acts like destabilizing anti-friction).",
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
      body:
        "Step 3 exposed linear L₂ collapse and negative predictions. Three fixes rescue νₜ training: SignedLog1p (z = sign(νₜ)·ln(1 + |νₜ|/s)) balances gradients across all 8 orders of magnitude; Global Upstream Camber gives wake nodes upstream blade-turning context so they know where the shear layer deflects; and Realizability Wall Clamp enforces νₜ ≥ 0 physically. Toggle BOTH switches ON to watch green SignedLog1p snap onto the wake peak (Rel L₂ < 0.35).",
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
        "What does transforming eddy viscosity via z = sign(νₜ) ln(1 + |νₜ|/s) accomplish during gradient descent?",
      options: [
        "It compresses 8 orders of magnitude smoothly so tiny 10⁻⁶ wall values and large 10² wake spikes receive balanced gradient updates",
        "It clamps all wake spikes strictly down to 1.0 m²/s",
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
    const outer = insetSafe(safe, 16);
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
        const padL = 52;
        const padR = 24;
        const pw = Math.max(40, sInner.w - padL - padR);
        const rx = sInner.x + padL + ((clamp(reExp, 4.5, 8.0) - 4.0) / 4.0) * pw;
        return [
          {
            id: "reynolds",
            x: clamp(rx, sInner.x + padL + 6, sInner.x + padL + pw - 6),
            y: sInner.cy,
            radius: 9,
            label: `Re = 10^${reExp.toFixed(1)}`
          }
        ];
      }

      const kc = getEffectiveKc(state.sim, state.params);
      const padL = 42;
      const padR = 16;
      const pw = botInner.w - padL - padR;
      const logKMax = Math.log10(128);
      const kcX = botInner.x + padL + (Math.log10(kc) / logKMax) * pw;
      const probeX = topInner.x + 38 + state.sim.probeXFrac * Math.max(40, topInner.w - 54);

      const lesHandles: DragHandle[] = [
        {
          id: "probe",
          x: clamp(probeX, topInner.x + 20, topInner.x + topInner.w - 20),
          y: topInner.cy,
          radius: 8,
          label: "Velocity Probe"
        },
        {
          id: "kc",
          x: clamp(kcX, botInner.x + padL + 6, botInner.x + padL + pw - 6),
          y: botInner.cy,
          radius: 8,
          label: `Cutoff kc=${kc}`
        }
      ];
      return state.mode === "guided"
        ? lesHandles.filter((h) => isHandleFocused(state, h.id))
        : lesHandles;
    }

    const epochs = getEffectiveEpochs(state.sim, state.params);
    const padL = 46;
    const padR = 16;
    const pw = topInner.w - padL - padR;
    const probeX = topInner.x + padL + state.sim.probeYFrac * pw;
    const epPw = botInner.w - padL - padR;
    const epX = botInner.x + padL + ((epochs - 10) / 290) * epPw;

    const nutHandles: DragHandle[] = [
      {
        id: "probe",
        x: clamp(probeX, topInner.x + padL + 8, topInner.x + padL + pw - 8),
        y: topInner.cy,
        radius: 8,
        label: `y=${(-1 + 2 * state.sim.probeYFrac).toFixed(2)}`
      },
      {
        id: "epochs",
        x: clamp(epX, botInner.x + padL + 8, botInner.x + padL + epPw - 8),
        y: botInner.cy,
        radius: 8,
        label: `${epochs} Epochs`
      }
    ];
    return state.mode === "guided"
      ? nutHandles.filter((h) => isHandleFocused(state, h.id))
      : nutHandles;
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);
    const { topBox, botBox } = splitPanels(outer);
    const topInner = innerFromPanel(topBox, outer.fullW, outer.fullH);
    const botInner = innerFromPanel(botBox, outer.fullW, outer.fullH);
    const mode = String(ctx.params.mode ?? "les");

    if (mode === "les") {
      if (handleId === "reynolds") {
        const sInner = sim._scalingInner ?? innerFromPanel(outer, outer.fullW, outer.fullH);
        const padL = 52;
        const padR = 24;
        const pw = Math.max(40, sInner.w - padL - padR);
        const frac = clamp((ctx.x - (sInner.x + padL)) / pw, 0, 1);
        sim.reOverride = clamp(Math.round((4.0 + frac * 4.0) * 10) / 10, 4.5, 8.0);
        return;
      }
      if (handleId === "probe") {
        sim.probeXFrac = clamp((ctx.x - (topInner.x + 38)) / Math.max(40, topInner.w - 54), 0.04, 0.96);
        return;
      }
      if (handleId === "kc") {
        const padL = 42;
        const padR = 16;
        const pw = botInner.w - padL - padR;
        const frac = clamp((ctx.x - (botInner.x + padL)) / pw, 0.04, 1);
        sim.kcOverride = clamp(Math.round(Math.pow(10, frac * Math.log10(128))), 2, 128);
        return;
      }
    }

    if (handleId === "probe") {
      const padL = 46;
      const padR = 16;
      const pw = topInner.w - padL - padR;
      sim.probeYFrac = clamp((ctx.x - (topInner.x + padL)) / pw, 0.04, 0.96);
      return;
    }
    if (handleId === "epochs") {
      const padL = 46;
      const padR = 16;
      const pw = botInner.w - padL - padR;
      const frac = clamp((ctx.x - (botInner.x + padL)) / pw, 0, 1);
      sim.epochsOverride = clamp(Math.round(10 + frac * 290), 10, 300);
    }
  },
  draw: (ctx, safe, state) => {
    const outer = insetSafe(safe, 16);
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
          `Re = 10^${reExp.toFixed(1)} · DNS = ${formatSci(scaling.dns)} cells · RANS = ${formatSci(scaling.rans)} cells`,
          PALETTE.red
        );
        state.sim._scalingInner = { x: sInner.x, y: sInner.y, w: sInner.w, h: sInner.h };

        ctx.save();
        ctx.beginPath();
        ctx.rect(sInner.x, sInner.y, sInner.w, sInner.h);
        ctx.clip();

        const padL = 52;
        const padR = 24;
        const padT = 22;
        const padB = 34;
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
        ctx.font = "500 10px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        for (const expCells of [4, 8, 12, 16]) {
          const gy = yOfCells(Math.pow(10, expCells));
          ctx.beginPath();
          ctx.moveTo(sInner.x + padL, gy);
          ctx.lineTo(sInner.x + padL + pw, gy);
          ctx.stroke();
          ctx.fillText(`10^${expCells}`, sInner.x + padL - 6, gy + 3);
        }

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

        // Dots + top-left stacked summary pills
        series.forEach((s, idx) => {
          const dy = yOfCells(s.val);
          ctx.beginPath();
          ctx.arc(curX, dy, 5, 0, Math.PI * 2);
          ctx.fillStyle = s.color;
          ctx.fill();
          ctx.strokeStyle = PALETTE.white;
          ctx.lineWidth = 1.5;
          ctx.stroke();

          drawPillLabel(
            ctx,
            `${s.label} (${s.slope}): ${formatSci(s.val)}`,
            sInner.x + padL + 10,
            sInner.y + padT + 14 + idx * 24,
            { align: "left", color: s.color, border: `${s.color}55` }
          );
        });

        ctx.font = "500 10px ui-monospace, monospace";
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "center";
        for (const e of [4, 5, 6, 7, 8]) {
          ctx.fillText(`Re = 10^${e}`, xOfRe(Math.pow(10, e)), sInner.y + sInner.h - 8);
        }

        ctx.restore();

        for (const h of handles) {
          drawDragHandle(ctx, h, {
            hovered: state.hoveredHandle === h.id,
            active: state.activeHandle === h.id,
            accent: PALETTE.red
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

      const padL = 38;
      const padR = 16;
      const padT = 14;
      const padB = 22;
      const pw = topInner.w - padL - padR;
      const ph = topInner.h - padT - padB;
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
      const pJ = clamp(Math.round(state.sim.probeXFrac * (les.nGrid - 1)), 0, les.nGrid - 1);
      const px = xOfJ(pJ);
      ctx.strokeStyle = PALETTE.purple;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, topInner.y + padT);
      ctx.lineTo(px, topInner.y + padT + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      drawPillLabel(ctx, "Full 128-Mode u(x)", topInner.x + padL + 8, topInner.y + padT + 10, {
        align: "left",
        color: PALETTE.slate,
        border: PALETTE.line
      });
      drawPillLabel(
        ctx,
        `ū_LES=${les.uResolved[pJ].toFixed(2)} · u'_sgs=${les.uSubgrid[pJ].toFixed(2)}`,
        topInner.x + padL + pw - 6,
        topInner.y + padT + 10,
        { align: "right", color: PALETTE.blue, border: `${PALETTE.blue}55` }
      );
      ctx.restore();

      // BOTTOM PANEL: 128-mode K41 spectrum E(k) with draggable kc
      const botInner = drawPanelFrame(
        ctx,
        botBox.x,
        botBox.y,
        botBox.w,
        botBox.h,
        "128-Mode Energy Spectrum E(k): Resolved vs Subgrid Stress",
        `Parseval k_tot = ${(les.tkeTotal).toFixed(2)} = ${les.tkeResolved.toFixed(2)} + ${les.tkeSubgrid.toFixed(2)}`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const bPadL = 42;
      const bPadR = 16;
      const bPadT = 14;
      const bPadB = 22;
      const bpw = botInner.w - bPadL - bPadR;
      const bph = botInner.h - bPadT - bPadB;
      const logKMax = Math.log10(128);
      const xOfK = (k: number) => botInner.x + bPadL + (Math.log10(k) / logKMax) * bpw;
      const yOfE = (e: number) => {
        const le = clamp(Math.log10(Math.max(1e-6, e)), -5.5, 0.5);
        return botInner.y + bPadT + (1 - (le + 5.5) / 6.0) * bph;
      };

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

      drawPillLabel(ctx, "Resolved LES", botInner.x + bPadL + 8, botInner.y + bPadT + 10, {
        align: "left",
        color: PALETTE.blue,
        border: `${PALETTE.blue}55`
      });
      drawPillLabel(ctx, "Subgrid SGS", botInner.x + bPadL + bpw - 8, botInner.y + bPadT + 10, {
        align: "right",
        color: PALETTE.orange,
        border: `${PALETTE.orange}55`
      });

      ctx.font = "500 9.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "center";
      for (const kv of [1, 4, 16, 64, 128]) {
        ctx.fillText(`k=${kv}`, xOfK(kv), botInner.y + botInner.h - 6);
      }
      ctx.restore();

      for (const h of handles) {
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "kc" ? PALETTE.orange : PALETTE.purple
        });
      }
      return;
    }

    // ========================================================================
    // MODE B: HEAVY-TAILED SA nu_t ANALYTICAL-GRADIENT SGD COMPARISON
    // ========================================================================
    const sgd = getSgdResult(state.sim, state.params);

    const topInner = drawPanelFrame(
      ctx,
      topBox.x,
      topBox.y,
      topBox.w,
      topBox.h,
      "Heavy-Tailed Spalart-Allmaras νₜ/ν Wake Profile (10⁻⁶ to 10²)",
      `LinMSE L₂=${sgd.linearRelL2.toFixed(2)} vs SignedLog1p L₂=${sgd.signedLogRelL2.toFixed(2)}`,
      PALETTE.green
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    const padL = 46;
    const padR = 16;
    const padT = 14;
    const padB = 22;
    const pw = topInner.w - padL - padR;
    const ph = topInner.h - padT - padB;
    const xOfY = (yn: number) => topInner.x + padL + ((clamp(yn, -1, 1) + 1) * 0.5) * pw;

    const maxNut = Math.max(40, ...sgd.sliceTrue, ...sgd.sliceSignedLogPred) * 1.12;
    const yOfVal = (v: number) =>
      topInner.y + padT + (1 - clamp((v + 12) / (maxNut + 12), 0, 1)) * ph;

    // Zero line (showing negative overshoots below)
    const yZero = yOfVal(0);
    ctx.fillStyle = "rgba(227, 73, 72, 0.06)";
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
    const pIdx = clamp(Math.round(state.sim.probeYFrac * (sgd.sliceY.length - 1)), 0, sgd.sliceY.length - 1);
    const probePx = xOfY(probeY);
    ctx.strokeStyle = PALETTE.purple;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(probePx, topInner.y + padT);
    ctx.lineTo(probePx, topInner.y + padT + ph);
    ctx.stroke();
    ctx.setLineDash([]);

    drawPillLabel(ctx, "True SA νₜ/ν", topInner.x + padL + 6, topInner.y + padT + 10, {
      align: "left",
      color: PALETTE.ink,
      border: PALETTE.line
    });
    drawPillLabel(
      ctx,
      `True=${sgd.sliceTrue[pIdx].toExponential(1)} · SLog=${sgd.sliceSignedLogPred[pIdx].toExponential(1)}`,
      topInner.x + padL + pw - 6,
      topInner.y + padT + 10,
      { align: "right", color: PALETTE.green, border: `${PALETTE.green}55` }
    );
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

    const bpL = 46;
    const bpR = 16;
    const bpT = 14;
    const bpB = 22;
    const bpw = botInner.w - bpL - bpR;
    const bph = botInner.h - bpT - bpB;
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

    drawPillLabel(ctx, `Trivial Mean Null (${sgd.nullRelL2.toFixed(2)})`, botInner.x + bpL + 8, yNull - 12, {
      align: "left",
      color: PALETTE.slate,
      border: PALETTE.line
    });
    drawPillLabel(ctx, "Linear MSE", botInner.x + bpL + bpw - 8, botInner.y + bpT + 10, {
      align: "right",
      color: PALETTE.red,
      border: `${PALETTE.red}55`
    });
    drawPillLabel(ctx, "SignedLog1p + Global + Clamp", botInner.x + bpL + bpw - 8, botInner.y + bpT + 30, {
      align: "right",
      color: PALETTE.green,
      border: `${PALETTE.green}55`
    });

    ctx.font = "500 9.5px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.sub;
    ctx.textAlign = "right";
    for (const ev of [0, 0.5, 1.0]) {
      ctx.fillText(ev.toFixed(1), botInner.x + bpL - 5, yOfErr(ev) + 3);
    }
    ctx.restore();

    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "epochs" ? PALETTE.green : PALETTE.purple
      });
    }
  },
  Inspector: Lab18Inspector
};
