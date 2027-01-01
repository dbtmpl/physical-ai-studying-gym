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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: LES & SA νₜ Loss",
      body: "Watch cream swirl in a cup of coffee: one large stir breaks into medium curls and then microscopic wisps until viscosity smooths them into heat. In this lab, you will see why simulating every swirl over a full aircraft wing breaks supercomputers, how engineers filter or average turbulence into closure models, and why naive neural-network losses collapse on those closure fields.",
      callout: "128-mode spectral LES filtering, DNS-to-RANS grid scaling, and live analytical-gradient SGD on heavy-tailed Spalart-Allmaras νₜ.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-dilemma",
      kicker: "Turbulence Physics & ML",
      title: "Why Full-Wing Turbulence Breaks Both Grids and Naive Losses",
      body: "Over a real wing, this **turbulent energy cascade** passes kinetic energy down to millimeter swirls following Kolmogorov's power law $E(k) \\propto k^{-5/3}$, so resolving every eddy in 3D would take over `10¹⁵` cells. Engineers therefore resolve only large eddies (**LES**) or average fluctuations into steady closure models (**RANS**). Yet when training neural surrogates on those closures, eddy viscosity spikes sharply inside thin wakes while sitting near zero across `92%` of the domain.\n\nOn screen right now are a 1D `128`-mode turbulent velocity slice $u(x)$ (top) and its **wavenumber energy spectrum** $E(k)$ (bottom, wide eddies on the left and tiny ripples on the right). Next, we split this spectrum with a spatial filter.",
      callout: "Large slow eddies carry most kinetic energy on the left of $E(k)$, while tiny ripples form a decaying $k^{-5/3}$ tail on the right.",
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
      title: "Splitting Big Eddies From Subgrid Swirls at Cutoff kc",
      body: "Slide 1 showed turbulent energy spread across `128` spatial wavenumbers. **Large-Eddy Simulation (LES)** skips resolving the tiniest swirls by low-pass filtering at **cutoff wavenumber** $k_c \\sim \\pi / \\Delta$ (for grid spacing $\\Delta$). That splits velocity cleanly into two pieces: $u(x) = \\bar{u}_{\\text{LES}}(x) + u'_{\\text{sgs}}(x)$. Smooth eddies ($k \\le k_c$, blue curve $\\bar{u}_{\\text{LES}}$) run directly on the mesh, while unresolved **subgrid-scale (SGS)** fluctuations ($k > k_c$, orange tail $u'_{\text{sgs}}$) are modeled.\n\nWhy not just delete those tiny swirls? Nonlinear advection lets small eddies drain momentum out of large eddies through a real physical **subgrid shear stress** $\\tau_{\\text{sgs}}$ (in Pascals). **Smagorinsky's** model represents that drain with eddy viscosity $\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$, using Smagorinsky constant $C_S$ and resolved strain rate $|\\bar{S}|$. Quick gut check: cutting grid width $\\Delta$ in half shrinks $\\nu_{\\text{sgs}}$ by $4\\times$.\n\nBy **Parseval's identity**, total **Turbulent Kinetic Energy** splits cleanly at $k_c$: $\\langle u'^2 \\rangle = \\langle u'^2_{\\text{res}} \\rangle + \\langle u'^2_{\\text{sgs}} \\rangle$. Next, we check how 3D grid cost explodes with flight speed.",
      callout: "Raising cutoff $k_c$ transfers turbulent kinetic energy from the orange modeled tail into the blue resolved curve.",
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
      body: "Slide 2 showed that raising filter cutoff $k_c$ captures more turbulent energy directly. So why not refine the mesh until zero subgrid stress remains? Look at the new **log-log scaling chart** on screen, where power laws ($N \\sim Re^p$) appear as straight lines with slope $p$.\n\nThe horizontal axis is **Reynolds number** $Re = U L / \\nu$, comparing flow inertia to molecular viscosity $\\nu$. As flight speed climbs toward $Re = 10^7$, the tiniest viscous swirl, the **Kolmogorov microscale** $\\eta \\sim Re^{-3/4}$, shrinks dramatically in all three directions.\n\nResolving every 3D eddy down to $\\eta$ with **Direct Numerical Simulation (DNS)** takes $(L/\\eta)^3 \\sim Re^{9/4}$ cells, shooting past `10¹⁵` cells on a single wing. Modeling outer swirls gives **Wall-Resolved LES (WRLES)** ($Re^{13/7}$), modeling the inner wall layer too gives **Wall-Modeled LES (WMLES)** ($Re$), and averaging all fluctuations into steady equations gives industrial **RANS** ($\\sim \\ln Re$) via closure fields like **Spalart-Allmaras** eddy viscosity $\\nu_t$. Next, we see why $\\nu_t$ trips up neural networks.",
      callout: "On log-log axes, steep red DNS climbs to quadrillions of cells at flight Reynolds numbers while green RANS stays tractable.",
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
      title: "Heavy-Tailed Dimensionless νt/ν & the Trivial Mean Null",
      body: "Slide 3 explained why aircraft design relies on RANS closure models like **Spalart-Allmaras** eddy viscosity $\\nu_t$. Engineers divide it by air's molecular viscosity ($\\nu \\approx 1.5 \\times 10^{-5}\\text{ m}^2/\\text{s}$) to get the dimensionless ratio $\\nu_t / \\nu$. On screen now is a cross-wake slice ($y \\in [-1, 1]$) cutting from calm outer air across a turbine blade's narrow turbulent wake core near $y = 0$.\n\nNotice the extreme **heavy-tailed skew**: `92%` of grid points sit in quiet outer air near `10⁻⁶`, while `8%` inside the narrow wake core shoot up eight orders of magnitude to `10²`.\n\nTo grade any neural predictor honestly, we track **Relative L₂ error** ($\\|\\hat{y} - y\\|_2 / \\|y\\|_2$, where `0` is exact) calibrated against the **trivial mean null**, a flat constant baseline predicting the global average everywhere. Next, we watch plain squared-error training stall right beside that trivial baseline.",
      callout: "Always calibrate skewed fields against the trivial mean null: red Linear MSE stalls right beside that flat constant baseline.",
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
      title: "Why Linear MSE + Local Stencils Produce Negative νt",
      body: "Slide 4 revealed the eight-decade gulf between quiet outer air (`10⁻⁶`) and narrow wake cores (`10²`). Watch what breaks when we train a neural surrogate via **Stochastic Gradient Descent (SGD)** over dataset passes (**epochs**) using plain **Linear MSE**, $\\mathcal{L}_{\\text{MSE}} = \\frac{1}{N}\\sum_i (\\hat{\\nu}_{t,i} - \\nu_{t,i})^2$.\n\nDo a quick gut check on the weights. Because squaring amplifies amplitude ratios quadratically, a `10%` error on a `10²` wake peak carries $(10^7)^2 = 10^{14}$ times more squared-error weight than a `10%` error on a `10⁻⁵` outer point! Linear SGD completely ignores the `92%` quiet floor and stalls near the constant mean null.\n\nWorse, look at the shaded red band below zero: an unclamped linear regressor routinely predicts $\\nu_t < 0$. Negative eddy viscosity is **never real turbulence**. It is a **purely numerical neural artifact** acting like anti-friction that pumps fake energy into a coupled CFD solver until it explodes. Next, we apply three surgical fixes.",
      callout: "Without log compression and physical bounds, SGD stalls near the null baseline and spills into destabilizing negative eddy viscosity.",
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
      title: "Three Surgical Fixes: SignedLog1p, Global Camber & νt >= 0",
      body: "Slide 5 exposed two distinct defects breaking naive turbulence surrogates: an eight-decade dynamic-range skew and local geometric blindness. Three surgical fixes solve both cleanly.\n\nFirst, **SignedLog1p** transforms targets via $z = \\operatorname{sign}(\\nu_t/\\nu)\\ln(1 + |\\nu_t/\\nu|/s)$, using knee scale $s$ to compress all eight decades smoothly so quiet walls and loud wakes share balanced gradients. Quick gut check: at $\\nu_t = 0$, $\\ln(1) = 0$ with finite slope, avoiding the blowup of raw $\\ln(0)$.\n\nSecond, **Global Upstream Camber** gives each wake node upstream blade turning context so the network knows where the deflected wake sits in $y$ (mirroring global physics attention). Third, a **Realizability Wall Clamp** enforces $\\nu_t \\ge 0$ physically so predictions never act as anti-friction. With all three active on screen, the green curve nails both the `10⁻⁶` floor and the `10²` peak. Next, you explore LES filtering firsthand.",
      callout: "Pairing SignedLog1p compression, global upstream camber, and a $\\nu_t \\ge 0$ realizability clamp recovers both the floor and wake peak.",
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
        "Slide 2 partitioned a `128`-mode turbulent signal into resolved eddies $\\bar{u}_{\\text{LES}}(x)$ and modeled subgrid fluctuations $u'_{\\text{sgs}}(x)$. At the starting coarse cutoff ($k_c = 6$), only the broadest swirls appear in the blue curve while a large fraction of kinetic energy sits inside the orange subgrid tail.\n\nBecause the energy spectrum decays steeply like $k^{-5/3}$, a student estimates that resolving just the first `15` to `20` wavenumbers already captures well over `90%` of total **Turbulent Kinetic Energy (TKE)** and makes subgrid stress negligible. Test that estimate across the wavenumber spectrum (while inspecting the velocity split with the probe) to find where resolved TKE truly crosses `90%` in the fine inertial range.",
      tryPrompt:
        "Falsify the student's low-cutoff estimate by finding the spectral filter regime where explicitly resolved TKE exceeds `90%` and probing the velocity split.",
      presetPatch: { mode: "les", cutoffKc: 6, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
      visibleControls: ["cutoffKc"],
      visibleLayers: ["field", "spectrum"],
      focusHandles: ["kc", "probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Locate the fine inertial-range filter regime where explicitly resolved Turbulent Kinetic Energy exceeds `90%`.",
        hint: "By Parseval's identity, total TKE equals resolved plus subgrid energy; how far into the inertial subrange must cutoff $k_c$ advance before the orange tail drops below `10%`, and how does $\\Delta \\sim \\pi/k_c$ affect $\\nu_{\\text{sgs}} = (C_S\\Delta)^2|\\bar{S}|$?",
        check: (sim, params) => {
          const kc = getEffectiveKc(sim as TurbulenceClosureNutSim, params);
          const les = getLesResult(sim as TurbulenceClosureNutSim, params);
          return kc >= 48 && les.resolvedFraction >= 0.90;
        },
        progressText: (sim, params) => {
          const les = getLesResult(sim as TurbulenceClosureNutSim, params);
          return `Cutoff kc = ${les.cutoffKc}/128 · Resolved TKE = ${(les.resolvedFraction * 100).toFixed(1)}% · SGS τ = ${les.tauSubgrid.toFixed(2)} Pa`;
        }
      },
      whyExplanation:
        "You just refuted the low-cutoff estimate and verified Parseval's exact energy partition across a $k^{-5/3}$ cascade. Even though $E(k)$ decays rapidly, its long inertial tail still carries substantial energy past $k = 20$, so capturing `> 90%` of TKE requires refining deep into the inertial subrange ($k_c \\ge 48$). Shrinking filter width $\\Delta \\sim \\pi/k_c$ quarters Smagorinsky eddy viscosity $\\nu_{\\text{sgs}} = (C_S\\Delta)^2|\\bar{S}|$ each time $k_c$ doubles, trading much lower closure error against `8x` more 3D cells per doubling.",
      takeaway:
        "Parseval's identity partitions turbulent kinetic energy cleanly at $k_c$, trading lower subgrid-model reliance against cubic 3D grid cost.",
      formalization: {
        label: "Spatial LES Filtering & Parseval Split",
        formula:
          "\\bar{u}(x) + u'_{\\text{sgs}}(x) = u(x), \\qquad \\langle u'^2 \\rangle = \\langle u'^2_{\\text{res}} \\rangle + \\langle u'^2_{\\text{sgs}} \\rangle",
        note:
          "Sharp spectral filtering at $k_c \\sim \\pi/\\Delta$ partitions all 128 modes exactly by Parseval's identity, while Smagorinsky models subgrid stress via $\\nu_{\\text{sgs}} = (C_S\\Delta)^2|\\bar{S}|$.",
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
          body: "Step 1 showed that raising the LES cutoff captures more turbulent energy directly and shrinks closure error. So why do aircraft designers not simply push grid resolution all the way down to zero modeled stress? We now switch from the 1D spectrum to a full-screen **log-log grid-complexity chart**, where power laws ($N \\sim Re^p$) draw as straight lines with slope $p$.\n\nEvery horizontal grid band jumps cell count by ten thousand (`10⁴` to `10¹⁶`). Compare four modeling rungs side by side: **DNS** (down to the viscous Kolmogorov scale $\\eta$), **WRLES** (Wall-Resolved LES), **WMLES** (Wall-Modeled LES), and **RANS** ($\\sim \\ln Re$). Next, you will test how fast 3D DNS explodes at commercial flight speeds.",
          callout: "Every vertical grid band on this log-log chart jumps cell count by `10,000x`, exposing how fast steep DNS hits a compute wall.",
          presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 5.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
          visibleLayers: ["scaling"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now, the vertical Reynolds-number cursor rests at a laboratory wind-tunnel value ($Re = 10^5$), where even high-resolution simulations look manageable. Because Kolmogorov's viscous scale shrinks as $\\eta \\sim Re^{-3/4}$, 3D **DNS** cells scale as $Re^{9/4}$, **WRLES** as $Re^{13/7}$, **WMLES** as $Re$, and **RANS** as $\\ln Re$.\n\nExtrapolating from $Re = 10^5$, a colleague claims that raising Reynolds number `100x` to commercial aircraft cruise ($Re = 10^7$) should multiply 3D DNS grid cells by roughly `100x` as well. Test that linear-extrapolation claim by moving into the commercial cruise regime where red DNS crosses `10¹⁵` cells, then answer the scaling check.",
      tryPrompt:
        "Falsify the linear-extrapolation claim by reaching the commercial flight Reynolds regime where 3D DNS crosses `10¹⁵` cells, then answer the scaling check.",
      presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 5.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
      visibleControls: ["reynoldsExp"],
      visibleLayers: ["scaling"],
      focusHandles: ["reynolds"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Reach the commercial-aircraft flight Reynolds regime where 3D DNS crosses the quadrillion-cell (`10¹⁵`) barrier.",
        hint: "If 3D DNS scales as $N_{\\text{DNS}} \\sim Re^{9/4}$, by how many orders of magnitude does cell count jump when $Re$ increases by two orders of magnitude from $10^5$ to $10^7$?",
        check: (sim, params) => getEffectiveReExp(sim as TurbulenceClosureNutSim, params) >= 7.0,
        progressText: (sim, params) => {
          const reExp = getEffectiveReExp(sim as TurbulenceClosureNutSim, params);
          const sc = computeTurbGridScaling(Math.pow(10, reExp));
          return `Re = 10^${reExp.toFixed(1)} · DNS = ${formatSci(sc.dns)} cells vs RANS = ${formatSci(sc.rans)} cells`;
        }
      },
      whyExplanation:
        "You just refuted the linear-extrapolation claim and hit the physical compute wall governing industrial aerodynamics. Because $\\eta \\sim Re^{-3/4}$ shrinks in all three axes, $N_{\\text{DNS}} \\sim (L/\\eta)^3 \\sim Re^{9/4}$ jumps by $100^{9/4} \\approx 31{,}600\\times$ between $10^5$ and $10^7$, shooting past `10¹⁵` cells. Industrial design therefore turns to RANS closures ($\\sim \\ln Re$) like Spalart-Allmaras $\\nu_t$, trading unsteady separated-wake fidelity for tractable single-node compute.",
      microCheck: {
        question:
          "An aerospace team runs 3D DNS on a scaled model at $Re = 10^5$ and wants to increase Reynolds number `100x` to full-wing cruise ($Re = 10^7$). Using $N_{\\text{DNS}} \\sim Re^{9/4}$ versus $N_{\\text{WMLES}} \\sim Re$, by approximately what factor does 3D DNS cell count multiply across that `100x` jump in $Re$?",
        options: [
          "By $100^{9/4} = 10^{4.5} \\approx 31{,}600\\times$ (crossing $10^{15}$ cells), whereas WMLES multiplies by `100x` and RANS grows only logarithmically.",
          "By `100x`, matching WMLES linearly because Kolmogorov scale $\\eta$ shrinks only normal to the wing.",
          "By $100^{3/4} \\approx 32\\times$, because viscosity damps small eddies faster at higher flight speeds.",
          "By $100^{3} = 10^{6}\\times$ for spatial cells alone, even before counting extra explicit timesteps."
        ],
        correctIndex: 0,
        hint: "Substitute $Re_2 / Re_1 = 10^2$ into $(Re_2 / Re_1)^{9/4} = (10^2)^{2.25}$ to find the spatial cell-count multiplier?",
        explanation:
          "In 3D, resolving down to $\\eta \\sim Re^{-3/4}$ along all three axes scales spatial cells as $(L/\\eta)^3 \\sim Re^{9/4}$. Raising $Re$ by $10^2$ therefore multiplies spatial cells by $(10^2)^{9/4} = 10^{4.5} \\approx 31{,}600\\times$ (note that $Re^3$ is total *space-time* cost including timesteps, not spatial cells alone)."
      },
      takeaway:
        "Kolmogorov's scale shrinks as $Re^{-3/4}$, driving 3D DNS cells as $Re^{9/4}$ and forcing industrial aerodynamics toward RANS closures.",
      formalization: {
        label: "DNS → WRLES → WMLES → RANS Complexity",
        formula:
          "N_{\\text{DNS}} \\sim Re^{9/4}, \\quad N_{\\text{WRLES}} \\sim Re^{13/7}, \\quad N_{\\text{WMLES}} \\sim Re, \\quad N_{\\text{RANS}} \\sim \\ln Re",
        note:
          "At flight $Re = 10^7$, DNS exceeds $10^{15}$ cells, forcing industrial CFD to model unresolved turbulence via RANS closures such as Spalart-Allmaras $\\nu_t$.",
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
          title: "From Grid Scaling to Training on Heavy-Tailed νt/ν",
          body: "Step 2 proved why full aircraft simulations rely on RANS closure fields such as dimensionless Spalart-Allmaras eddy viscosity $\\nu_t / \\nu$ (dividing turbulent viscosity by air viscosity $\\nu \\approx 1.5 \\times 10^{-5}\\text{ m}^2/\\text{s}$). Now we switch to training a neural surrogate with analytical **Stochastic Gradient Descent (SGD)** across a blade wake slice ($y \\in [-1, 1]$, wake core near $y = 0$).\n\nHere is the trap: `92%` of mesh nodes sit in quiet outer air near `10⁻⁶`, while `8%` inside the narrow wake spike up to `10²`. We track **Relative L₂ error** ($\\|\\hat{y} - y\\|_2 / \\|y\\|_2$) and **Log-MAE** (average error in orders of magnitude) calibrated directly against the **trivial mean null**. Next, test whether longer training can rescue plain Linear MSE.",
          callout: "Plain Linear MSE ignores `92%` of quiet outer nodes and stalls right near the constant trivial mean null baseline.",
          presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 60, useGlobalCamber: false, wallClamp: false },
          visibleLayers: ["nut"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "On screen right now, the top plot traces dimensionless $\\nu_t / \\nu$ across the wake ($y \\in [-1, 1]$, with the shaded red band marking unphysical $\\nu_t < 0$), and the bottom plot tracks **SGD convergence** (Relative $L_2$ versus training **epochs**). At `60` epochs, the unclamped local **Linear MSE** model hovers near the gray trivial mean null.\n\nInspecting that early plateau, an ML engineer claims the model is merely undertrained: running SGD several times longer will let plain Linear MSE recover both the `10⁻⁶` quiet floor and the `10²` wake peak. Test that undertraining hypothesis deep into late-stage optimization and check whether Linear MSE ever separates from the null baseline or stops dipping below zero.",
      tryPrompt:
        "Test the undertraining hypothesis by evaluating plain Linear MSE deep into late-stage training and comparing it against the trivial mean null.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 60, useGlobalCamber: false, wallClamp: false },
      visibleControls: ["sgdEpochs"],
      visibleLayers: ["nut"],
      focusHandles: ["epochs", "probe"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Test the undertraining claim deep in late-stage optimization to verify whether extra epochs rescue Linear MSE from the null baseline.",
        hint: "When `8%` of wake cells sit at `10²` and `92%` of outer cells sit at `10⁻⁶`, does running more epochs change the `10¹⁴` squared-gradient imbalance or supply missing upstream camber context?",
        check: (sim, params) => getEffectiveEpochs(sim as TurbulenceClosureNutSim, params) >= 180,
        progressText: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return `${sgd.epochs} epochs · Linear MSE Rel L₂ = ${sgd.linearRelL2.toFixed(3)} vs Null ${sgd.nullRelL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just refuted the undertraining hypothesis: extra compute cannot fix a mis-scaled objective or missing spatial context. Because `92%` of nodes sit near `10⁻⁶` while `8%` spike to `10²`, raw squared error lets rare wake peaks dominate gradients by fourteen orders of magnitude, trapping the regressor near the trivial mean null (`~0.88` vs `~0.90` null) while spilling into unphysical $\\nu_t < 0$. Even worse, raw $L_2$ alone hides the catastrophic multi-decade `Log-MAE` failure in the quiet outer air.",
      takeaway:
        "Raw linear L2 loss lets rare wake spikes drown out `92%` of near-zero cells, stalling near the trivial mean null regardless of training length.",
      formalization: {
        label: "Heavy-Tailed SA νₜ Skew & L₂ Collapse",
        formula:
          "\\frac{\\nu_t}{\\nu} \\in [10^{-6},\\, 10^2], \\qquad \\mathcal{L}_{\\text{MSE}} = \\frac{1}{N}\\sum_i (\\hat{\\nu}_{t,i} - \\nu_{t,i})^2",
        note:
          "When 92% of mesh nodes lie near $10^{-6}$ and 8% spike to $10^2$, local stencils trained with plain squared error stall near the trivial mean null.",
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
          body: "Step 3 proved that adding more epochs leaves plain Linear MSE trapped near the trivial mean null. To fix the surrogate cleanly, we separate three distinct engineering jobs. First, **SignedLog1p** ($z = \\operatorname{sign}(\\nu_t/\\nu)\\ln(1 + |\\nu_t/\\nu|/s)$) compresses the eight-decade dynamic range using knee scale $s$ so every order of magnitude contributes evenly to gradient descent.\n\nSecond, **Global Upstream Camber** informs downstream wake nodes how upstream blade turning shifted the wake centerline in $y$. Third, the **Realizability Wall Clamp** enforces $\\nu_t \\ge 0$ physically so predictions never inject destabilizing anti-friction into CFD. Next, you will test whether loss compression alone is enough.",
          callout: "Each safeguard solves a separate defect: log compression balances gradients, global camber locates the wake, and clamping protects stability.",
          presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: false, wallClamp: false },
          visibleLayers: ["nut"],
          focusHandles: [],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Even with **SignedLog1p** compression active on the green curve at `180` epochs, the model currently runs with local stencils only and unclamped outputs, still missing the deflected wake peak and leaking into the red $\\nu_t < 0$ band.\n\nSeeing the log-compressed loss already in place, a colleague argues that `SignedLog1p` alone should suffice without extra upstream geometry conditioning or hard physical output bounds. Test which architectural and physical safeguards are actually required to bring green **SignedLog1p** Relative $L_2$ well below the null baseline with zero negative viscosity, then answer the gradient-scaling check.",
      tryPrompt:
        "Falsify the loss-only claim by finding the architectural and physical safeguards that bring SignedLog1p Relative L₂ well below the null with zero negative viscosity, then answer the check.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: false, wallClamp: false },
      visibleControls: ["useGlobalCamber", "wallClamp", "sgdEpochs"],
      visibleLayers: ["nut"],
      focusHandles: ["epochs", "probe"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Achieve sharp wake recovery (Relative $L_2$ well below the null baseline) with strictly non-negative eddy viscosity.",
        hint: "Why can a purely local wake stencil not predict where upstream blade turning deflected the wake centerline, and what output safeguard prevents $\\hat{\\nu}_t$ from crossing below zero?",
        check: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return Boolean(params.useGlobalCamber) && Boolean(params.wallClamp) && sgd.signedLogRelL2 < 0.35;
        },
        progressText: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return `SignedLog1p Rel L₂ = ${sgd.signedLogRelL2.toFixed(3)} · Global=${Boolean(params.useGlobalCamber) ? "On" : "Off"} · Clamp=${Boolean(params.wallClamp) ? "On" : "Off"}`;
        }
      },
      microCheck: {
        question:
          "A neural turbulence surrogate makes an identical `10%` relative prediction error at two mesh points: one in the wake peak ($\\nu_t/\\nu = 10^2$) and one in quiet outer air ($\\nu_t/\\nu = 10^{-5}$). Under plain Linear MSE, how much larger is the squared-error weight of the wake point?",
        options: [
          "`10x` larger, because `10%` scales linearly with error.",
          "`10^7x` larger, matching the linear ratio between `10²` and `10⁻⁵`.",
          "`10^14x` larger, because squaring the `10⁷` amplitude ratio yields $(10^7)^2 = 10^{14}$.",
          "Identical weight at both points, because both carry the same `10%` relative error."
        ],
        correctIndex: 2,
        hint: "What is the amplitude ratio $10^2 / 10^{-5}$, and what happens to that ratio when Mean Squared Error squares $(0.1\\,\\nu_t)$?",
        explanation:
          "The two values differ by a factor of $10^2 / 10^{-5} = 10^7$. Because Linear MSE squares residuals $(0.1\\,\\nu_t)^2$, the wake point outweighs the outer point by $(10^7)^2 = 10^{14}$, completely drowning out quiet-flow gradients until `SignedLog1p` compresses the dynamic range."
      },
      whyExplanation:
        "You just refuted the loss-only claim by combining all three ingredients of a reliable neural turbulence closure. `SignedLog1p` balances gradients across eight decades, global upstream camber propagates blade deflection across the wake (matching global physics attention), and hard $\\nu_t \\ge 0$ clamping prevents anti-diffusive solver blowup. The engineering tradeoff: global attention adds cross-mesh token routing overhead, and hard ReLU clamping can zero out gradients on strongly negative pre-activations unless paired with smooth `softplus` or log-space supervision.",
      takeaway:
        "Combining SignedLog1p compression, global upstream conditioning, and $\\nu_t \\ge 0$ realizability recovers both the `10⁻⁶` floor and `10²` wake peak.",
      formalization: {
        label: "SignedLog1p Transform & Global Physics Attention",
        formula:
          "z = \\operatorname{sign}(\\nu_t)\\ln\\!\\left(1 + \\frac{|\\nu_t|}{s}\\right), \\qquad \\hat{\\nu}_t = \\max\\!\\big(0,\\, s(e^{|\\hat{z}|}-1)\\operatorname{sign}(\\hat{z})\\big)",
        note:
          "Log-space compression balances gradients across all 8 decades, while global conditioning tokens in physics transformers link upstream blade camber to downstream wake deflection.",
        citations: ["geotransolver2025", "flare2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab18-q1-les-parseval",
      title: "Doubling LES Cutoff kc: Energy Partition & Smagorinsky Scaling",
      question:
        "In a spectral LES simulation, an engineer doubles the cutoff wavenumber $k_c$ (halving filter width $\\Delta = \\pi / k_c$). Assuming resolved strain rate $|\\bar{S}|$ stays comparable, how do resolved TKE fraction and Smagorinsky eddy viscosity $\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$ respond?",
      options: [
        "Resolved TKE fraction decreases while $\\nu_{\\text{sgs}}$ doubles because smaller grids generate stronger turbulence.",
        "Resolved TKE fraction rises (shifting energy out of the subgrid tail by Parseval's identity) while $\\nu_{\\text{sgs}}$ drops by roughly `4x` because $\\Delta^2$ quarters.",
        "Resolved TKE fraction rises while $\\nu_{\\text{sgs}}$ drops by `2x`, scaling linearly with filter width $\\Delta$.",
        "Both resolved TKE and $\\nu_{\\text{sgs}}$ stay unchanged because total kinetic energy is invariant under Parseval's identity."
      ],
      correctIndex: 1,
      hint: "In $\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$, what exponent sits on $\\Delta$ when $\\Delta$ is replaced by $\\Delta / 2$, and which side of $k_c$ grows in $E(k)$?",
      explanation:
        "By Parseval's identity, total TKE is fixed while doubling $k_c$ moves inertial modes from the modeled subgrid tail into the resolved field. Meanwhile, halving filter width $\\Delta$ divides $\\Delta^2$ by `4`, quartering Smagorinsky eddy viscosity $\\nu_{\\text{sgs}}$ and shrinking reliance on the closure model.",
      presetPatch: { mode: "les", cutoffKc: 56, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["field", "spectrum"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab18-q2-dns-exponent",
      title: "Why WRLES Scales Almost as Steeply as DNS Near Walls",
      question:
        "On an aircraft wing at high Reynolds number, Wall-Resolved LES ($Re^{13/7}$) still scales nearly as steeply as DNS ($Re^{9/4}$), whereas Wall-Modeled LES ($Re$) drops the exponent dramatically. What physical length scale causes that jump between WRLES and WMLES?",
      options: [
        "Free-stream wingtip vortices shrink as $Re^{-2}$ far from the wing, dominating WRLES cell counts.",
        "RANS and WMLES discard air's molecular viscosity $\\nu$ from the momentum equations completely.",
        "Near solid walls, energy-bearing inner-layer streaks scale with microscopic viscous wall units $\\delta_\\nu = \\nu / u_\\tau$, forcing WRLES to pack most of its cells inside the inner boundary layer unless a wall model replaces it.",
        "WRLES requires a uniform cubic grid like LBM, whereas WMLES allows unstructured meshes."
      ],
      correctIndex: 2,
      hint: "Where in a wall-bounded boundary layer do energy-producing eddies shrink with viscous length $\\delta_\\nu = \\nu / u_\\tau$ rather than outer boundary-layer thickness $\\delta$?",
      explanation:
        "In free wakes, energy-bearing eddies scale with wake width, keeping LES affordable. Near solid wings, however, inner-layer streaks shrink with $\\delta_\\nu = \\nu / u_\\tau \\propto Re^{-0.9}$, forcing WRLES to spend almost all of its $Re^{13/7}$ cells in the innermost `10%` of the boundary layer; modeling that inner layer drops WMLES to $\\mathcal{O}(Re)$.",
      presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 7.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["scaling"],
      hudIndices: [0, 1]
    },
    {
      id: "lab18-q3-null-baseline",
      title: "Catching Collapse With the Trivial Mean Null & Log-MAE",
      question:
        "A team trains a linear-MSE neural surrogate on heavy-tailed Spalart-Allmaras $\\nu_t/\\nu \\in [10^{-6}, 10^2]$ and reports `0.88` Relative $L_2$ error without checking a baseline. Why is comparing against the trivial constant-mean null (`~0.90`) and `Log-MAE` mandatory?",
      options: [
        "Because the trivial constant-mean predictor always yields `0.00` Relative $L_2$ on heavy-tailed distributions.",
        "Because `0.88` Relative $L_2$ proves the network already recovered the `10⁻⁶` laminar floor accurately.",
        "Because subtracting the trivial mean null automatically transforms linear MSE into `SignedLog1p` loss.",
        "Because on heavy-tailed wakes, `0.88` Relative $L_2$ is barely better than predicting one flat constant everywhere (`0.90`), and `Log-MAE` exposes multi-decade failure across the `92%` quiet floor."
      ],
      correctIndex: 3,
      hint: "If a zero-skill constant average already scores `~0.90` Relative $L_2$ on a field where `92%` of points sit near zero, what does `0.88` actually prove about learned wake physics?",
      explanation:
        "On heavily skewed fields, a collapsed model hovering near the global mean still achieves `~0.88` to `0.90` Relative $L_2$ while missing the `10⁻⁶` quiet floor by several orders of magnitude. Pairing Relative $L_2$ with `Log-MAE` and the trivial mean null exposes collapse immediately.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: false },
      visibleLayers: ["nut"],
      hudIndices: [0, 1]
    },
    {
      id: "lab18-q4-signedlog1p",
      title: "Why SignedLog1p Beats Raw ln(y) Near Zero",
      question:
        "When compressing heavy-tailed eddy viscosity $\\nu_t/\\nu \\in [10^{-6}, 10^2]$ for SGD, why do production surrogates use `SignedLog1p` $z = \\operatorname{sign}(y)\\ln(1 + |y|/s)$ rather than raw $\\ln(y)$?",
      options: [
        "Raw $\\ln(y)$ diverges to $-\\infty$ with exploding slope $1/y$ as $y \\to 0^+$ (and breaks on negative intermediate predictions), whereas `SignedLog1p` has finite slope $1/s$ at $y = 0$ while compressing $|y| \\gg s$ logarithmically.",
        "Raw $\\ln(y)$ clips every value above `1.0` flat, erasing the `10²` wake peak.",
        "`SignedLog1p` eliminates the need for upstream blade camber features on convective wakes.",
        "Raw $\\ln(y)$ cannot be inverted back to physical viscosity $\\nu_t$ after training."
      ],
      correctIndex: 0,
      hint: "Compare the derivative $d(\\ln y)/dy = 1/y$ against $d(\\text{SignedLog1p})/dy = 1/(s + |y|)$ as $y$ approaches `0`?",
      explanation:
        "As $y \\to 0^+$, $\\ln(y) \\to -\\infty$ and its derivative $1/y \\to \\infty$, letting machine-zero freestream noise explode gradients (and failing entirely if any noisy label or prediction turns negative). Adding knee scale $s$ in `SignedLog1p` keeps $dz/dy = 1/(s + |y|)$ bounded at $1/s$ near zero while matching logarithmic relative scaling for $|y| \\gg s$.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["nut"],
      hudIndices: [1, 2]
    },
    {
      id: "lab18-q5-realizability-clamp",
      title: "Parabolic Blowup From Negative Eddy Viscosity",
      question:
        "An unclamped neural surrogate predicts $\\nu_t = -2\\nu$ in a quiet outer region and feeds effective diffusivity $\\nu_{\\text{eff}} = \\nu + \\nu_t$ into a coupled RANS momentum solver. What mathematical pathology crashes the solver?",
      options: [
        "Negative $\\nu_t$ zeroes out the convective acceleration term $(\\mathbf{u}\\cdot\\nabla)\\mathbf{u}$, freezing the wake.",
        "Effective viscosity turns negative ($\\nu_{\\text{eff}} = -\\nu < 0$), converting parabolic momentum diffusion into an ill-posed backward heat equation that amplifies short-wavelength modes exponentially like anti-friction.",
        "Negative $\\nu_t$ lowers the local Courant number below zero, forcing the timestep $\\Delta t$ to grow infinitely large.",
        "Negative $\\nu_t$ reverses the direction of the physical pressure gradient $\\nabla p$ everywhere."
      ],
      correctIndex: 1,
      hint: "For the diffusion operator $\\partial_t u = \\nu_{\\text{eff}} u_{xx}$, what happens to a high-wavenumber Fourier mode $e^{i k x}$ over time $e^{-\\nu_{\\text{eff}} k^2 t}$ when $\\nu_{\\text{eff}} < 0$?",
      explanation:
        "A Fourier mode of wavenumber $k$ evolves under diffusion as $\\exp(-\\nu_{\\text{eff}} k^2 t)$. Whenever $\\nu_t < -\\nu$ makes $\\nu_{\\text{eff}} < 0$, the exponent flips positive and grows explosively as $\\exp(+|\\nu_{\\text{eff}}| k^2 t)$, fastest at the finest grid scale until the CFD solver blows up.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: true },
      visibleLayers: ["nut"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab18-intro-1",
      slideIds: ["intro-0-overview", "intro-1-dilemma"],
      title: "Kolmogorov K41 Inertial Subrange & Dissipation Cutoff",
      category: "theory",
      formula:
        "E(k) = C_K \\varepsilon^{2/3} k^{-5/3}, \\qquad \\eta = \\left(\\frac{\\nu^3}{\\varepsilon}\\right)^{1/4}",
      markdown:
        "In high-Reynolds 3D homogeneous turbulence, dimensional analysis of a constant inter-scale energy flux $\\varepsilon$ yields Kolmogorov's 1941 spectrum $E(k) = C_K \\varepsilon^{2/3} k^{-5/3}$ (with $C_K \\approx 1.5$) bridging large energy-containing eddies $L$ to the viscous dissipation microscale $\\eta = (\\nu^3 / \\varepsilon)^{1/4}$ [@pope2000]. Substituting $\\varepsilon \\sim U^3 / L$ yields $\\eta / L \\sim Re^{-3/4}$. Note the subtle intermittency correction: real dissipation concentrates in sparse vortex filaments, slightly steepening high-order structure functions beyond pure K41 scaling.",
      citations: ["pope2000"]
    },
    {
      id: "dd-lab18-intro-2",
      slideId: "intro-2-les-split",
      title: "LES Convolution Filtering, Smagorinsky & Dynamic Germano Closure",
      category: "theory",
      formula:
        "\\bar{u}_i(\\mathbf{x}) = \\int G_\\Delta(\\mathbf{x}-\\mathbf{r}) u_i(\\mathbf{r})\\,d\\mathbf{r}, \\qquad \\tau_{ij}^{\\text{sgs}} = \\overline{u_i u_j} - \\bar{u}_i\\bar{u}_j \\approx -2\\nu_{\\text{sgs}}\\bar{S}_{ij}",
      markdown:
        "Low-pass filtering Navier-Stokes produces the unclosed subgrid stress $\\tau_{ij}^{\\text{sgs}} = \\overline{u_i u_j} - \\bar{u}_i\\bar{u}_j$ because filtering does not commute with quadratic products [@pope2000; @ferziger2020]. Constant-coefficient Smagorinsky ($\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$) drains energy cleanly in isotropic wakes but is famously over-dissipative in laminar shear and near solid walls where $\\nu_{\\text{sgs}}$ fails to vanish. Production LES therefore uses the **dynamic Germano-Lilly** procedure (computing $C_S(\\mathbf{x}, t)$ from a second test filter) or **WALE** to restore exact $y^3$ near-wall damping.",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-lab18-intro-3",
      slideId: "intro-3-scaling",
      title: "Derivation of DNS, WRLES, WMLES & RANS Cell Scaling",
      category: "systems",
      formula:
        "N_{\\text{DNS}} \\sim Re^{9/4}, \\quad N_{\\text{WRLES}} \\sim Re^{13/7}, \\quad N_{\\text{WMLES}} \\sim Re, \\quad N_{\\text{RANS}} \\sim \\ln Re",
      markdown:
        "With $\\eta / L \\sim Re^{-3/4}$, isotropic 3D DNS requires $(L/\\eta)^3 \\sim Re^{9/4}$ cells (and $\\mathcal{O}(Re^3)$ total space-time updates under CFL) [@pope2000]. For wall-bounded flows, Choi and Moin showed that resolving near-wall streaks at fixed viscous units ($\\Delta x^+ \\sim 50, \\Delta z^+ \\sim 15$) with skin-friction law $c_f \\sim Re^{-1/7}$ yields $N_{\\text{WRLES}} \\sim Re^{13/7}$ [@ferziger2020]. Modeling the inner `10%` of the boundary layer lets WMLES track outer thickness $\\delta \\propto Re^{-1/7}$ at $\\mathcal{O}(Re)$ cells, while steady RANS needs only stretched wall-normal points scaling as $\\ln Re$.",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-lab18-intro-4",
      slideId: "intro-4-nut-skew",
      title: "Spalart-Allmaras One-Equation Transport Closure",
      category: "theory",
      formula:
        "\\frac{D\\tilde{\\nu}}{Dt} = c_{b1}\\tilde{S}\\tilde{\\nu} - c_{w1} f_w\\left(\\frac{\\tilde{\\nu}}{d}\\right)^2 + \\frac{1}{\\sigma}\\left[\\nabla\\cdot\\big((\\nu + \\tilde{\\nu})\\nabla\\tilde{\\nu}\\big) + c_{b2}|\\nabla\\tilde{\\nu}|^2\\right]",
      markdown:
        "In aerospace RANS, the Spalart-Allmaras model solves one transport PDE for working variable $\\tilde{\\nu}$, balancing vorticity production, wall-distance destruction ($1/d^2$), and turbulent diffusion, then recovers $\\nu_t = \\tilde{\\nu}\\,f_{v1}(\\chi)$ with $\\chi = \\tilde{\\nu}/\\nu$ and $f_{v1} = \\chi^3/(\\chi^3 + c_{v1}^3)$ [@ferziger2020]. That cubic damping $f_{v1}$ suppresses eddy viscosity rapidly inside the viscous sublayer while keeping freestream air near `10⁻⁶`, naturally creating the eight-decade heavy tail across thin wakes [@pope2000].",
      citations: ["ferziger2020", "pope2000"]
    },
    {
      id: "dd-lab18-intro-5",
      slideId: "intro-5-mse-collapse",
      title: "Heavy-Tail Gradient Dominance & Backward-Parabolic Blowup",
      category: "architecture",
      formula:
        "\\nabla_{\\hat{\\nu}_t}\\mathcal{L}_{\\text{MSE}} = \\frac{2}{N}(\\hat{\\nu}_{t,i} - \\nu_{t,i}), \\qquad \\nu_{\\text{eff}} = \\nu + \\nu_t < 0 \\implies \\text{ill-posed}",
      markdown:
        "Under raw MSE on fields spanning `[10⁻⁶, 10²]`, gradient norms are monopolized by the top `1%` to `8%` wake peaks, creating an ill-conditioned loss landscape where `92%` of outer nodes contribute vanishing signal (`10⁻¹⁴` relative weight) [@geotransolver2025]. Worse, coupling an unclamped surrogate with $\\nu_t < -\\nu$ into a RANS momentum solve flips the sign of effective diffusivity $\\nu_{\\text{eff}} = \\nu + \\nu_t$, turning parabolic viscous damping into an ill-posed backward heat equation that amplifies highest-wavenumber grid modes exponentially [@pope2000].",
      citations: ["geotransolver2025", "pope2000"]
    },
    {
      id: "dd-lab18-intro-6",
      slideId: "intro-6-signedlog",
      title: "Invertible SignedLog1p Bijection & Multi-Scale Physics Attention",
      category: "architecture",
      formula:
        "z = \\operatorname{sign}(y)\\ln\\!\\left(1 + \\frac{|y|}{s}\\right), \\qquad \\frac{dz}{dy} = \\frac{1}{s + |y|}",
      markdown:
        "Unlike raw $\\ln(y)$, which diverges at $y \\to 0^+$ and breaks on negative values, `SignedLog1p` is a $C^1$ bijection on $(-\\infty, \\infty)$ with finite slope $1/s$ at zero and logarithmic slope $1/|y|$ for $|y| \\gg s$, turning MSE in $z$-space into smooth relative-error regression across all eight decades [@geotransolver2025]. Note the inverse-map caveat: inverting $\\hat{y} = s(e^{|\\hat{z}|}-1)$ amplifies tail errors exponentially if $\\hat{z}$ overshoots, so production transformers (`GeoTransolver`, `FLARE`) combine `SignedLog1p` with global geometry tokens and physical-space validation [@flare2025].",
      citations: ["geotransolver2025", "flare2025"]
    },
    {
      id: "dd-lab18-step-1",
      slideId: "les-128-filtering",
      title: "Parseval Energy Split & Pope's 80% LES Resolution Criterion",
      category: "theory",
      formula:
        "\\frac{1}{N}\\sum_{j=0}^{N-1} u_j'^2 = \\sum_{k=1}^{k_c} E(k) + \\sum_{k=k_c+1}^{N/2} E(k), \\qquad \\frac{k_{\\text{res}}}{k_{\\text{tot}}} \\ge 0.80",
      markdown:
        "By Parseval's theorem for orthogonal Fourier modes, sharp spectral filtering splits turbulent kinetic energy with zero cross-term overlap between resolved ($k \\le k_c$) and subgrid ($k > k_c$) bands [@pope2000]. Pope's classic benchmark for well-resolved LES requires resolving at least `80%` of local TKE explicitly; note that in physical-space finite-volume LES, smooth top-hat or Gaussian box filters overlap across $k_c$, so numerical discretization dissipation interacts directly with the explicit SGS model [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-lab18-bridge-2",
      slideId: "bridge-les-to-scaling",
      title: "Why Near-Wall Streaks Dominate Wall-Bounded LES Cost",
      category: "systems",
      formula:
        "y^+ = \\frac{y\\,u_\\tau}{\\nu}, \\qquad \\delta_\\nu = \\frac{\\nu}{u_\\tau} \\propto Re^{-0.9}",
      markdown:
        "In free shear layers (jets and wakes), energy-containing eddies scale with shear-layer thickness $\\delta$ independently of $Re$, keeping LES grids nearly $Re$-invariant [@pope2000]. Near solid aircraft wings, however, self-sustaining buffer-layer streaks scale with the viscous length $\\delta_\\nu = \\nu / u_\\tau$, forcing Wall-Resolved LES to place `> 90%` of its $Re^{13/7}$ cells inside the innermost `10%` of the boundary layer [@ferziger2020]. Replacing that inner buffer with an algebraic or ODE wall stress model cuts cell counts to $\\mathcal{O}(Re)$.",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-lab18-step-2",
      slideId: "dns-to-rans-scaling",
      title: "Hybrid RANS-LES (DES) & Neural Surrogate Acceleration",
      category: "systems",
      formula:
        "\\tilde{d}_{\\text{DES}} = \\min\\left(d_{\\text{wall}},\\; C_{\\text{DES}}\\Delta_{\\max}\\right)",
      markdown:
        "Because cruise-Reynolds DNS (`> 10¹⁵` cells) stays unreachable for routine wing optimization, industrial CFD bridges the gap with **Detached Eddy Simulation (DES)** and **DDES**, substituting $\\tilde{d}_{\\text{DES}}$ for wall distance $d$ in Spalart-Allmaras so attached boundary layers run in cheap RANS while massive separated wakes switch seamlessly to scale-resolving LES [@pope2000; @ferziger2020]. Neural operators trained on RANS/DES campaigns then compress multi-hour design sweeps into milliseconds [@geotransolver2025].",
      citations: ["pope2000", "ferziger2020", "geotransolver2025"]
    },
    {
      id: "dd-lab18-bridge-3",
      slideId: "bridge-scaling-to-nut",
      title: "Null-Model Calibration & Dual Linear/Log Diagnostics",
      category: "systems",
      formula:
        "\\text{Rel }L_2 = \\frac{\\|\\hat{y} - y\\|_2}{\\|y\\|_2}, \\qquad \\text{Log-MAE} = \\frac{1}{N}\\sum_{i=1}^N \\left|\\log_{10}(\\hat{y}_i + \\epsilon) - \\log_{10}(y_i + \\epsilon)\\right|",
      markdown:
        "On heavy-tailed fields spanning eight decades, any single metric can deceive: Relative $L_2$ is dominated by peak wake amplitudes (`10²`) while missing `10⁻⁶` laminar errors completely, whereas `Log-MAE` weights every decade equally but can understate a `30%` peak-amplitude error that skews aerodynamic drag [@geotransolver2025]. Auditing both metrics simultaneously alongside the trivial constant-mean null immediately exposes silent training collapse or tail starvation.",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-lab18-step-3",
      slideId: "nut-linear-collapse",
      title: "Local Receptive-Field Blindness in Convective Wakes",
      category: "architecture",
      formula:
        "y_{\\text{wake}}(x) = y_{\\text{TE}} + \\int_{x_{\\text{TE}}}^{x} \\tan\\theta_{\\text{camber}}(\\xi)\\,d\\xi",
      markdown:
        "Turbulent wakes are governed by hyperbolic advection from upstream solid surfaces: a mesh node five chord lengths downstream sits in a laminar-looking local neighborhood that carries zero geometric clue about upstream blade camber unless information propagates across hundreds of cells [@geotransolver2025]. Purely local message-passing GNNs suffer severe oversquashing over that hop distance, whereas global low-rank physics-attention layers (`GeoTransolver`, `FLARE`) route upstream geometry tokens across the entire wake in $\\mathcal{O}(N)$ complexity [@flare2025].",
      citations: ["geotransolver2025", "flare2025"]
    },
    {
      id: "dd-lab18-bridge-4",
      slideId: "bridge-collapse-to-fixes",
      title: "Choosing Knee Scale s in SignedLog1p Regression",
      category: "architecture",
      formula:
        "z(y) = \\operatorname{sign}(y)\\ln\\!\\left(1 + \\frac{|y|}{s}\\right) \\approx \\begin{cases} y/s & |y| \\ll s \\\\ \\operatorname{sign}(y)\\ln(|y|/s) & |y| \\gg s \\end{cases}",
      markdown:
        "The knee parameter $s$ partitions the target range into a linear band ($|y| \\ll s$) and a logarithmic compression band ($|y| \\gg s$) [@geotransolver2025]. Setting $s$ too small (`10⁻¹²`) wastes model capacity fitting meaningless floating-point noise in the laminar freestream, while setting $s$ too large (`10`) reverts the transform back to raw linear MSE and brings back heavy-tail collapse. Selecting $s \\sim 10^{-3}$ to $10^{-2}$ (or the dataset's lower physically active quantile) balances all active turbulent decades cleanly.",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-lab18-step-4",
      slideId: "signedlog1p-global-clamp",
      title: "Hard Realizability Projection vs Soft Penalty Constraints",
      category: "architecture",
      formula:
        "\\hat{\\nu}_t = \\max\\!\\big(0,\\, s(e^{|\\hat{z}|}-1)\\operatorname{sign}(\\hat{z})\\big) \\quad \\text{or} \\quad \\hat{\\nu}_t = s\\,\\text{softplus}(\\hat{z})",
      markdown:
        "Adding a soft penalty $\\lambda\\,\\mathbb{E}[\\max(0, -\\hat{\\nu}_t)^2]$ to the loss still allows small negative leaks on out-of-distribution wings, which can crash a coupled RANS momentum solver via backward diffusion [@pope2000; @geotransolver2025]. Hard architectural projection guarantees $\\hat{\\nu}_t \\ge 0$ identically at every cell; note the optimization nuance that applying a hard ReLU *during* backpropagation kills gradients on negative pre-activations, so training smoothly in unconstrained `SignedLog1p` $z$-space and clamping post-inversion (or using `softplus`) preserves clean gradients everywhere [@flare2025].",
      citations: ["pope2000", "geotransolver2025", "flare2025"]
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
