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
      body: "Watch cream swirl in a cup of coffee: one big stir breaks into medium curls, which break into tiny ripples until viscosity smooths them into heat. Over a commercial jetliner wing, that turbulent **energy cascade** spans from meter-wide wingtip vortices all the way down to microscopic millimeter eddies. Resolving every swirl directly on a 3D mesh would demand more than `10¹⁵` cells, far beyond today's supercomputers.\n\nEngineers therefore resolve only large eddies or average turbulence away using closure models (**LES** and **RANS**), which sets up a second surprise when training fast neural surrogates: turbulent viscosity fields spike sharply inside thin wakes while sitting near zero across `92%` of the air. On screen right now are a 1D `128`-mode turbulent velocity slice $u(x)$ (top) and its **wavenumber energy spectrum** $E(k)$ (bottom, where small $k$ on the left means large slow swirls and large $k$ on the right means tiny ripples). Next, we split this spectrum with a spatial filter.",
      callout: "Large slow eddies carry most of the kinetic energy on the left of E(k), while tiny ripples form a long high-k tail on the right.",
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
      body: "Slide 1 showed turbulent energy spread across `128` spatial frequencies, from wide gusts to tiny ripples. **Large-Eddy Simulation (LES)** avoids resolving the tiniest swirls by applying a filter at **cutoff wavenumber** $k_c$, which acts like a grid mesh of cell width $\\Delta$. Everything smoother than the grid ($k \\le k_c$, blue curve $\\bar{u}_{\\text{LES}}$) is simulated directly, while tiny leftover **subgrid-scale (SGS)** fluctuations ($k > k_c$, orange tail $u'_{\\text{sgs}}$) are modeled mathematically.\n\nWhy can we not simply discard those tiny unresolved swirls? Even small eddies pull momentum out of large eddies, exerting a physical **subgrid shear stress** $\\tau_{\\text{sgs}}$ (measured in Pascals). The classic **Smagorinsky** model represents that drain with an effective **eddy viscosity** $\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$, where $C_S$ is the Smagorinsky constant and $|\\bar{S}|$ is local flow stretch rate. By **Parseval's identity**, total **Turbulent Kinetic Energy** ($\\text{TKE} = \\frac{1}{2}\\langle u'^2 \\rangle$) partitions cleanly at $k_c$ between blue resolved energy and orange modeled stress. Next, we ask how grid cost grows with flight speed.",
      callout: "Moving cutoff kc rightward shifts more turbulent kinetic energy from the orange modeled tail into the blue resolved curve.",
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
      body: "Slide 2 showed that raising the filter cutoff $k_c$ captures more turbulent energy directly, so why not refine the mesh until zero subgrid stress remains? Look at the new **log-log scaling chart** on screen, where power laws ($N \\sim Re^p$) appear as straight lines with slope $p$. The horizontal axis is **Reynolds number** $Re = U L / \\nu$, which compares flow inertia to air's molecular viscosity $\\nu$. As flight speed climbs toward $Re = 10^7$, the smallest viscous swirl, called the **Kolmogorov scale** $\\eta \\sim Re^{-3/4}$, shrinks dramatically.\n\nResolving every 3D eddy down to $\\eta$ with **Direct Numerical Simulation (DNS)** requires $Re^{9/4}$ cells, shooting past `10¹⁵` cells on a single wing. Modeling tiny outer swirls gives **Wall-Resolved LES (WRLES)** ($Re^{13/7}$), modeling the thin wall layer too gives **Wall-Modeled LES (WMLES)** ($Re$), and averaging all turbulent fluctuations into steady equations gives industrial **RANS** ($\\sim \\ln Re$) via closure fields like **Spalart-Allmaras** eddy viscosity $\\nu_t$. Next, we examine what makes learning $\\nu_t$ so treacherous for neural networks.",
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
      body: "Slide 3 explained why aircraft design relies on RANS closure models such as **Spalart-Allmaras** eddy viscosity $\\nu_t$. Engineers usually work with the dimensionless ratio $\\nu_t / \\nu$, dividing turbulent mixing viscosity by air's molecular viscosity ($\\nu \\approx 1.5 \\times 10^{-5}\\text{ m}^2/\\text{s}$). On screen now is a cross-wake slice ($y \\in [-1, 1]$) cutting from calm outer air across a turbine blade's narrow turbulent wake core near $y = 0$.\n\nNotice the extreme **heavy-tailed skew**: `92%` of grid points lie in quiet outer air near `10⁻⁶`, while just `8%` inside the narrow wake core shoot up eight orders of magnitude to `10²`. To judge any neural predictor honestly, we track **Relative L₂ error** ($\\|\\hat{y} - y\\|_2 / \\|y\\|_2$, where `0` is exact and `1` means predicting zero) and always calibrate it against the **trivial mean null**, a dumb baseline that predicts one flat constant average everywhere. Next, we see why standard squared-error training fails on this field.",
      callout: "Always check skewed fields against the trivial mean null: red Linear MSE stalls right beside that flat constant baseline.",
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
      body: "Slide 4 introduced the eight-decade span between quiet outer air (`10⁻⁶`) and narrow wake cores (`10²`). Watch what happens when we train a neural surrogate using **Stochastic Gradient Descent (SGD)** over repeated passes through the wake dataset (called **epochs**) with plain **Linear MSE** loss. Because squared error squares every amplitude ratio, a `10%` error on a `10²` wake peak carries `10¹⁴` times more gradient weight than a `10%` error on a `10⁻⁵` outer point.\n\nAs a result, linear SGD ignores the `92%` quiet floor and stalls near the constant mean null without learning the sharp wake shape. Even worse, look at the shaded red band below zero: an unclamped linear model routinely dips into $\\nu_t < 0$. Negative eddy viscosity is **never real turbulence**, it is a **purely numerical neural artifact** that acts like destabilizing anti-friction and injects fake energy into a coupled CFD solver until it explodes. Next, we introduce three surgical fixes.",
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
      body: "Slide 5 exposed two independent reasons naive surrogates collapse on eddy viscosity: an eight-decade dynamic-range skew and local geometric blindness. Three surgical fixes solve both cleanly. First, **SignedLog1p** transforms targets via $z = \\operatorname{sign}(\\nu_t/\\nu)\\ln(1 + |\\nu_t/\\nu|/s)$, where knee scale $s$ smoothly compresses all eight decades so quiet walls and loud wakes share balanced gradients while keeping smooth slopes near zero.\n\nSecond, **Global Upstream Camber** supplies each wake node with upstream blade turning context so the network knows where the deflected wake core sits in $y$ (just like global physics attention in modern transformers). Third, a **Realizability Wall Clamp** enforces $\\nu_t \\ge 0$ physically so predictions can never act as anti-friction. With all three active on screen, the green prediction locks tightly onto both the `10⁻⁶` floor and the `10²` peak. Next, you explore LES filtering directly.",
      callout: "Pairing SignedLog1p compression, global upstream camber, and a non-negative realizability clamp recovers both the floor and wake peak.",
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
        "Now let us test spatial LES filtering from Slide 2 directly on the live `128`-mode turbulent signal. Right now, the cutoff sits very low on the wavenumber spectrum, so only the broadest swirls appear in the blue resolved velocity $\\bar{u}_{\\text{LES}}(x)$ while most of the kinetic energy sits inside the orange unresolved subgrid stress $\\tau_{\\text{sgs}}$ modeled by Smagorinsky $\\nu_{\\text{sgs}}$.\n\nSlide the **Velocity Probe** along $x$ to compare resolved velocity against subgrid fluctuations, then move the spectral cutoff deeper into the finer eddies until explicitly resolved **Turbulent Kinetic Energy (TKE)** captures over `90%` of the total signal. Watch Smagorinsky eddy viscosity drop sharply as finer eddies move onto the resolved grid.",
      tryPrompt:
        "Move the spectral cutoff rightward into the finer inertial eddies until explicitly resolved kinetic energy exceeds 90%, and probe the velocity split along x.",
      presetPatch: { mode: "les", cutoffKc: 6, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
      visibleControls: ["cutoffKc"],
      visibleLayers: ["field", "spectrum"],
      focusHandles: ["kc", "probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Shift the LES filter into finer inertial eddies until explicitly resolved Turbulent Kinetic Energy captures well over 90% of the flow.",
        hint: "Drag the Cutoff handle rightward along the bottom energy spectrum (or raise the LES Cutoff Wavenumber slider) until the blue resolved TKE readout climbs past 90% and into the fine inertial range.",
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
        "You just demonstrated Parseval's exact energy partition across a turbulent spectrum. Refining the grid filter transfers kinetic energy out of the orange unresolved subgrid tail directly into the blue resolved velocity field, shrinking subgrid shear stress $\\tau_{\\text{sgs}}$ and Smagorinsky eddy viscosity $\\nu_{\\text{sgs}}$ so the simulation relies far less on closure approximations.",
      takeaway:
        "Parseval's theorem splits turbulent kinetic energy cleanly at cutoff $k_c$ between explicitly resolved eddies and modeled subgrid stresses.",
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
          body: "Step 1 showed that raising the LES cutoff captures more turbulent energy and reduces reliance on closure models. So why do aircraft engineers not simply push the grid cutoff all the way down to zero modeled stress? We now switch from the 1D spectrum to a full-screen **log-log grid-complexity chart**, where every power law ($N \\sim Re^p$) appears as a straight line with slope $p$.\n\nEvery horizontal band on this chart multiplies cell count by ten thousand (`10⁴` to `10¹⁶`). Compare four modeling rungs side by side: **DNS** (resolves down to the viscous Kolmogorov scale $\\eta$), **WRLES** (Wall-Resolved LES), **WMLES** (Wall-Modeled LES), and **RANS** ($\\sim \\ln Re$). Next, you will sweep into the commercial flight regime yourself.",
          callout: "Every vertical grid band on this log-log chart jumps cell count by 10,000x, exposing why steep DNS hits an impossible wall.",
          presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 5.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
          visibleLayers: ["scaling"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Right now, the vertical marker sits at a gentle laboratory Reynolds number where even high-resolution LES looks affordable. As flight speed and wing size rise, **Reynolds number** $Re = U L / \\nu$ climbs and the smallest dissipative swirl, the **Kolmogorov microscale** $\\eta \\sim Re^{-3/4}$, shrinks steeply. Resolving every 3D eddy directly with **DNS** therefore requires $(L/\\eta)^3 \\sim Re^{9/4}$ grid cells, while **WRLES** scales as $Re^{13/7}$, **WMLES** as $Re$, and **RANS** as $\\ln Re$.\n\nPush the Reynolds-number marker into the commercial aircraft flight regime where red **DNS** crosses the quadrillion-cell (`10¹⁵`) supercomputer barrier, compare the staggering cell gap against green **RANS**, and answer the scaling check.",
      tryPrompt:
        "Sweep the Reynolds-number handle into the commercial flight regime where red DNS crosses 10^15 cells, compare against green RANS, and answer the check.",
      presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 5.0, sgdEpochs: 180, useGlobalCamber: true, wallClamp: true },
      visibleControls: ["reynoldsExp"],
      visibleLayers: ["scaling"],
      focusHandles: ["reynolds"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Advance the flow into the commercial aircraft flight regime where 3D DNS breaches the quadrillion-cell supercomputer wall.",
        hint: "Drag the Reynolds-number handle rightward toward the high-Re flight end of the log-log chart until DNS reaches or exceeds 10^15 cells.",
        check: (sim, params) => getEffectiveReExp(sim as TurbulenceClosureNutSim, params) >= 7.0,
        progressText: (sim, params) => {
          const reExp = getEffectiveReExp(sim as TurbulenceClosureNutSim, params);
          const sc = computeTurbGridScaling(Math.pow(10, reExp));
          return `Re = 10^${reExp.toFixed(1)} · DNS = ${formatSci(sc.dns)} cells vs RANS = ${formatSci(sc.rans)} cells`;
        }
      },
      whyExplanation:
        "You just uncovered the exact physical compute wall governing industrial aerodynamics. Because the smallest turbulent eddies shrink as $Re^{-3/4}$ in every spatial axis, full 3D DNS grows as $Re^{9/4}$ and explodes past `10¹⁵` cells at commercial flight speeds. That insurmountable cost is why aircraft and turbine designers rely on RANS closures such as Spalart-Allmaras eddy viscosity $\\nu_t$.",
      microCheck: {
        question:
          "An aerospace team wants to switch a full-wing cruise simulation ($Re = 10^7$) from RANS to 3D Direct Numerical Simulation (DNS). How does required DNS cell count $N_{\\text{DNS}}$ scale with Reynolds number $Re$, and why does industrial design stay with RANS?",
        options: [
          "$N_{\\text{DNS}} \\sim Re^{9/4}$ (passing $10^{15}$ cells at $Re = 10^7$), whereas RANS scales gently as $\\ln Re$.",
          "$N_{\\text{DNS}} \\sim Re^{1/2}$, making full DNS cheaper than RANS at cruise speeds.",
          "$N_{\\text{DNS}}$ stays constant regardless of $Re$ because viscosity cancels out.",
          "$N_{\\text{DNS}}$ shrinks exponentially as flight speed increases because eddies flatten."
        ],
        correctIndex: 0,
        hint: "Compare the slopes of the red DNS line and green RANS line on the log-log scaling chart, recalling $\\eta \\sim Re^{-3/4}$ in 3D.",
        explanation:
          "Because Kolmogorov's viscous dissipation scale shrinks as $\\eta \\sim Re^{-3/4}$ along all three spatial dimensions, resolving every eddy requires $(L/\\eta)^3 \\sim Re^{9/4}$ cells (over `10¹⁵` at $Re = 10^7$), whereas RANS averages fluctuations into closure fields scaling like $\\ln Re$."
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
          body: "Step 2 proved why full aircraft simulations rely on RANS closure fields such as dimensionless Spalart-Allmaras eddy viscosity $\\nu_t / \\nu$ (dividing turbulent viscosity by air viscosity $\\nu \\approx 1.5 \\times 10^{-5}\\text{ m}^2/\\text{s}$). Now we switch to training a neural surrogate with analytical **Stochastic Gradient Descent (SGD)** across a blade wake slice ($y \\in [-1, 1]$, wake core near $y = 0$).\n\nHere is the trap: `92%` of mesh nodes sit in quiet outer air near `10⁻⁶`, while `8%` inside the narrow wake spike up to `10²`. We track **Relative L₂ error** ($\\|\\hat{y} - y\\|_2 / \\|y\\|_2$) and **Log-MAE** (average error in orders of magnitude, shown in the Inspector) calibrated directly against the **trivial mean null**. Next, test whether longer training can rescue plain Linear MSE.",
          callout: "Plain Linear MSE ignores 92% of quiet outer nodes and stalls right near the constant trivial mean null baseline.",
          presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 60, useGlobalCamber: false, wallClamp: false },
          visibleLayers: ["nut"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Look at the two panels now on screen: the top plot traces $\\nu_t / \\nu$ across the wake ($y \\in [-1, 1]$, with the shaded red band marking unphysical $\\nu_t < 0$), and the bottom plot tracks **SGD convergence** (Relative L₂ error versus training **epochs**). Right now, the model trains with plain **Linear MSE**, local stencils only, and no realizability clamp, stopping early in optimization.\n\nA common mistake in ML engineering is assuming a stagnant loss simply needs more compute. Push optimization deep into late-stage training using the **Epochs** handle or slider, and check whether red **Linear MSE** ever escapes the gray trivial mean null line or stops spilling into unphysical negative eddy viscosity.",
      tryPrompt:
        "Advance training deep into late-stage epochs to verify whether extra SGD passes let red Linear MSE escape the trivial constant-mean plateau.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 60, useGlobalCamber: false, wallClamp: false },
      visibleControls: ["sgdEpochs"],
      visibleLayers: ["nut"],
      focusHandles: ["epochs", "probe"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Run the unclamped local model deep into late training to confirm that extra epochs cannot rescue Linear MSE from the trivial null baseline.",
        hint: "Drag the Epochs handle rightward past the middle of the convergence curve (well into late training) and compare the red Linear MSE curve against the flat gray Null line.",
        check: (sim, params) => getEffectiveEpochs(sim as TurbulenceClosureNutSim, params) >= 180,
        progressText: (sim, params) => {
          const sgd = getSgdResult(sim as TurbulenceClosureNutSim, params);
          return `${sgd.epochs} epochs · Linear MSE Rel L₂ = ${sgd.linearRelL2.toFixed(3)} vs Null ${sgd.nullRelL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just proved that longer training cannot fix a mis-scaled objective or missing spatial context. Because `92%` of nodes sit near `10⁻⁶` while `8%` spike to `10²`, squared error lets rare wake spikes drown out quiet-flow gradients by fourteen orders of magnitude, stalling near the trivial mean null and dipping into destabilizing negative predictions.",
      takeaway:
        "Raw linear L2 loss lets rare wake spikes drown out 92% of near-zero cells, stalling near the trivial mean null no matter how long you train.",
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
          body: "Step 3 proved that adding more epochs leaves plain Linear MSE trapped near the trivial mean null. To fix the surrogate cleanly, we separate three distinct engineering jobs. First, **SignedLog1p** ($z = \\operatorname{sign}(\\nu_t/\\nu)\\ln(1 + |\\nu_t/\\nu|/s)$) compresses the eight-decade dynamic range using knee scale $s$ so every order of magnitude contributes evenly to gradient descent.\n\nSecond, **Global Upstream Camber** tells downstream wake nodes how upstream blade turning shifted the wake centerline in $y$. Third, the **Realizability Wall Clamp** enforces $\\nu_t \\ge 0$ physically so predictions never inject destabilizing anti-friction into CFD. Next, you will combine these safeguards and watch error collapse.",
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
        "Even with **SignedLog1p** compression active on the green curve, the surrogate currently lacks upstream blade context and physical non-negativity bounds, so it still misses the deflected wake core and leaks below zero. Remember that a local stencil in the wake cannot tell how sharply the upstream airfoil bent the flow unless global geometry features are supplied.\n\nUse the architecture and physics toggles below to restore both upstream geometric awareness and physical realizability so the green **SignedLog1p** curve snaps onto both the `10⁻⁶` outer floor and the `10²` wake peak with Relative L₂ far below the null baseline, then answer the gradient-scaling check.",
      tryPrompt:
        "Restore both upstream geometric context and physical non-negativity so the green SignedLog1p curve locks cleanly onto the outer floor and wake peak, then answer the check.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, useGlobalCamber: false, wallClamp: false },
      visibleControls: ["useGlobalCamber", "wallClamp", "sgdEpochs"],
      visibleLayers: ["nut"],
      focusHandles: ["epochs", "probe"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Restore upstream geometry conditioning and physical realizability so SignedLog1p sharply recovers the wake well below the trivial null baseline.",
        hint: "Enable both the Global Upstream Camber toggle and the Realizability Wall Clamp toggle while keeping late-stage epochs active, and watch SignedLog1p Relative L2 drop sharply.",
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
        hint: "First compute the amplitude ratio $10^2 / 10^{-5}$, then remember that Mean Squared Error squares every residual.",
        explanation:
          "The two values differ by a factor of $10^2 / 10^{-5} = 10^7$. Because Linear MSE squares residuals $(0.1\\,\\nu_t)^2$, the wake point outweighs the outer point by $(10^7)^2 = 10^{14}$, completely drowning out quiet-flow gradients until `SignedLog1p` compresses the dynamic range."
      },
      whyExplanation:
        "You just combined all three ingredients required for reliable neural turbulence closures. `SignedLog1p` equalizes gradient magnitudes across eight orders of magnitude, global upstream camber disambiguates where blade turning deflects the wake centerline, and enforcing $\\nu_t \\ge 0$ prevents unphysical anti-friction from destabilizing coupled RANS solvers.",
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
      title: "What Raising LES Cutoff kc Changes",
      question:
        "In spectral LES filtering $u(x) = \\bar{u}_{\\text{LES}}(x) + u'_{\\text{sgs}}(x)$, an engineer refines the mesh so the cutoff wavenumber $k_c$ moves from `10` up to `56`. How does the turbulent kinetic energy partition respond?",
      options: [
        "More energy shifts into the modeled subgrid stress $\\tau_{\\text{sgs}}$ while fewer eddies are solved directly.",
        "More kinetic energy moves from the orange subgrid tail into the explicitly resolved blue eddies, reducing reliance on the Smagorinsky closure.",
        "Total physical kinetic energy doubles because Parseval's identity breaks at finer grids.",
        "Grid cell count drops automatically to match steady RANS cost."
      ],
      correctIndex: 1,
      hint: "Compare the area of the energy spectrum left of $k_c$ (resolved) versus right of $k_c$ (subgrid) as $k_c$ increases.",
      explanation:
        "By Parseval's identity, total turbulent kinetic energy equals resolved plus subgrid energy. Raising cutoff $k_c$ resolves finer inertial eddies explicitly on the grid, leaving less kinetic energy in the unresolved tail for Smagorinsky $\\nu_{\\text{sgs}}$ to model.",
      presetPatch: { mode: "les", cutoffKc: 56, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["field", "spectrum"],
      hudIndices: [0, 1, 2]
    },
    {
      id: "lab18-q2-dns-exponent",
      title: "Scaling of WRLES vs DNS vs RANS",
      question:
        "At flight Reynolds number $Re = 10^7$, why does 3D DNS demand over `10¹⁵` cells while WRLES ($Re^{13/7}$), WMLES ($Re$), and RANS ($\\ln Re$) require dramatically smaller meshes?",
      options: [
        "Because RANS removes all fluid pressure gradients from the Navier-Stokes equations.",
        "Because DNS ignores the near-wall boundary layer and refines only the far-field sky.",
        "Because DNS resolves down to tiny Kolmogorov eddies $\\eta \\sim Re^{-3/4}$ everywhere in 3D, whereas LES and RANS replace small or near-wall swirls with models.",
        "Because $Re^{9/4}$ is numerically smaller than $\\ln Re$ once $Re$ exceeds `10⁶`."
      ],
      correctIndex: 2,
      hint: "Ask which physical eddy scales each method resolves explicitly on the mesh versus approximates with a turbulence closure.",
      explanation:
        "DNS must resolve every eddy down to viscous dissipation scale $\\eta \\sim Re^{-3/4}$ in all three axes, scaling as $(L/\\eta)^3 \\sim Re^{9/4}$. WRLES models isotropic tiny swirls, WMLES models the near-wall inner layer too, and RANS averages out all turbulent fluctuations into closure fields.",
      presetPatch: { mode: "les", cutoffKc: 32, reynoldsExp: 7.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["scaling"],
      hudIndices: [0, 1]
    },
    {
      id: "lab18-q3-null-baseline",
      title: "Checking Against the Trivial Mean Null",
      question:
        "A team reports that their linear-MSE neural surrogate achieves `0.88` Relative L₂ error on a heavy-tailed Spalart-Allmaras $\\nu_t/\\nu$ dataset. Why is checking that score against the trivial mean null (`~0.90`) mandatory?",
      options: [
        "Because the trivial constant-mean predictor always achieves `0.00` Relative L₂ error.",
        "Because neural surrogates cannot output numbers smaller than `100` without normalization.",
        "Because computing the null baseline speeds up GPU backpropagation by tenfold.",
        "Because on heavy-tailed fields, `0.88` Relative L₂ is almost indistinguishable from predicting a flat constant average everywhere, exposing training collapse."
      ],
      correctIndex: 3,
      hint: "Compare the red Linear MSE score against the gray Null baseline in Step 3.",
      explanation:
        "When `92%` of points sit near zero and `8%` spike sharply, a collapsed model hovering near the global mean still gets a Relative L₂ error around `0.88` to `0.90`. Calibrating every metric against the trivial mean null exposes immediately whether the network actually learned wake structure.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: false },
      visibleLayers: ["nut"],
      hudIndices: [0, 1]
    },
    {
      id: "lab18-q4-signedlog1p",
      title: "Why SignedLog1p Fixes Heavy-Tail Training",
      question:
        "How does transforming dimensionless eddy viscosity via $z = \\operatorname{sign}(\\nu_t/\\nu)\\ln(1 + |\\nu_t/\\nu|/s)$ cure heavy-tail gradient collapse during SGD?",
      options: [
        "It compresses eight orders of magnitude smoothly so tiny `10⁻⁶` wall values and `10²` wake spikes receive balanced gradient updates while handling zero smoothly.",
        "It clips every turbulent wake peak strictly down to `1.0` so wakes disappear.",
        "It eliminates any need for upstream blade geometry or camber conditioning.",
        "It converts viscous RANS equations into inviscid irrotational potential flow."
      ],
      correctIndex: 0,
      hint: "Compare how a factor-of-two error at `10⁻⁶` versus `10²` looks in raw linear space compared to log-compressed space.",
      explanation:
        "In raw linear MSE, `10²` wake spikes generate `10¹⁴` times larger squared gradients than `10⁻⁵` outer points for equal relative error. `SignedLog1p` maps multiplicative ratios into additive differences across all eight decades while staying smooth and invertible around zero.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: true, useGlobalCamber: true },
      visibleLayers: ["nut"],
      hudIndices: [1, 2]
    },
    {
      id: "lab18-q5-realizability-clamp",
      title: "Physical Meaning of the νt >= 0 Clamp",
      question:
        "An unclamped neural surrogate predicts slightly negative eddy viscosity ($\\nu_t < 0$) at `12%` of outer mesh cells and feeds that field into a coupled RANS momentum solver. What goes wrong?",
      options: [
        "Negative $\\nu_t$ automatically refines the CFD grid resolution by a factor of two.",
        "Negative eddy viscosity reverses the sign of turbulent diffusion, acting like anti-friction that injects fake kinetic energy and destabilizes the solver.",
        "The natural logarithm stops working for any positive number larger than `100`.",
        "Wake vortices switch smoothly from counterclockwise to clockwise spin with higher accuracy."
      ],
      correctIndex: 1,
      hint: "Think about the physical sign of diffusion: positive viscosity damps fluctuations, whereas negative viscosity amplifies them.",
      explanation:
        "In RANS closures, positive eddy viscosity $\\nu_t \\ge 0$ models net turbulent momentum mixing and energy dissipation. Allowing a neural artifact with $\\nu_t < 0$ inside a momentum solve creates backward anti-diffusion that amplifies tiny perturbations exponentially until the simulation diverges.",
      presetPatch: { mode: "nut_sgd", cutoffKc: 18, reynoldsExp: 6.0, sgdEpochs: 180, wallClamp: false, useGlobalCamber: true },
      visibleLayers: ["nut"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-lab18-intro-1",
      slideId: "intro-1-dilemma",
      title: "Kolmogorov K41 Inertial Subrange & Dissipation Cutoff",
      category: "theory",
      formula:
        "E(k) = C_K \\varepsilon^{2/3} k^{-5/3}, \\qquad \\eta = \\left(\\frac{\\nu^3}{\\varepsilon}\\right)^{1/4}",
      markdown:
        "In 3D homogeneous turbulence, Kolmogorov's 1941 theory predicts an inertial cascade where energy transfers conservatively from large energy-containing eddies toward tiny eddies following $E(k) \\propto k^{-5/3}$ until molecular viscosity $\\nu$ dissipates energy into heat at the Kolmogorov length scale $\\eta$ [@pope2000]. That huge scale separation is why direct simulation is astronomically expensive.",
      citations: ["pope2000"]
    },
    {
      id: "dd-lab18-intro-2",
      slideId: "intro-2-les-split",
      title: "LES Convolution Filtering & Subgrid Reynolds Stress",
      category: "theory",
      formula:
        "\\bar{u}_i(\\mathbf{x}) = \\int G_\\Delta(\\mathbf{x}-\\mathbf{r}) u_i(\\mathbf{r})\\,d\\mathbf{r}, \\qquad \\tau_{ij}^{\\text{sgs}} = \\overline{u_i u_j} - \\bar{u}_i\\bar{u}_j \\approx -2\\nu_{\\text{sgs}}\\bar{S}_{ij}",
      markdown:
        "Applying a low-pass spatial filter $G_\\Delta$ to the nonlinear convective term $\\partial_j(u_i u_j)$ produces an unclosed residual tensor $\\tau_{ij}^{\\text{sgs}} = \\overline{u_i u_j} - \\bar{u}_i\\bar{u}_j$ [@pope2000; @ferziger2020]. Smagorinsky's eddy-viscosity model closes this stress via $\\nu_{\\text{sgs}} = (C_S \\Delta)^2 |\\bar{S}|$, draining kinetic energy from resolved scales at the right statistical rate.",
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
        "Since $\\eta / L \\sim Re^{-3/4}$ in 3D, isotropic DNS scales as $(L/\\eta)^3 \\sim Re^{9/4}$ (and $Re^3$ including timestep count) [@pope2000]. In Wall-Resolved LES, inner-layer streaks shrink with viscous wall units ($\\Delta x^+ \\sim 50, \\Delta z^+ \\sim 15$), yielding Choi-Moin scaling $Re^{13/7}$. Wall-Modeled LES removes inner-layer scaling down to $\\mathcal{O}(Re)$, while steady RANS scales merely logarithmically with $Re$ [@ferziger2020].",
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
        "In aerospace RANS, the Spalart-Allmaras model solves one transport PDE for modified eddy viscosity $\\tilde{\\nu}$, balancing vorticity production, wall-distance destruction ($1/d^2$), and turbulent diffusion [@ferziger2020]. Because production is confined strictly to thin boundary layers and wakes while freestream air stays laminar, $\\nu_t/\\nu$ naturally spans eight orders of magnitude (`10⁻⁶` to `10²`).",
      citations: ["ferziger2020", "pope2000"]
    },
    {
      id: "dd-lab18-intro-5",
      slideId: "intro-5-mse-collapse",
      title: "Heavy-Tail Gradient Dominance & Anti-Diffusive Blowup",
      category: "architecture",
      formula:
        "\\nabla_{\\hat{\\nu}_t}\\mathcal{L}_{\\text{MSE}} = \\frac{2}{N}(\\hat{\\nu}_{t,i} - \\nu_{t,i}), \\qquad \\nu_{\\text{eff}} = \\nu + \\nu_t < 0 \\implies \\text{ill-posed}",
      markdown:
        "Under raw MSE on fields spanning `[10⁻⁶, 10²]`, optimizer step sizes are dominated entirely by the top `1%` to `8%` wake peaks while `92%` of outer nodes contribute vanishingly small gradients [@geotransolver2025]. Furthermore, if an unclamped regressor outputs $\\nu_t < -\\nu$, the effective momentum diffusivity turns negative, making the parabolic heat-like diffusion operator backward-in-time and exponentially unstable.",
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
        "Unlike raw $\\ln(y)$, which diverges as $y \\to 0^+$, `SignedLog1p` has finite slope $1/s$ at $y = 0$ and logarithmic derivative $1/|y|$ for $|y| \\gg s$, turning absolute MSE in $z$-space into approximate relative-error regression across all eight decades [@geotransolver2025]. Pairing this target transform with global low-rank physics tokens (`GeoTransolver`, `FLARE`) transmits upstream geometry across long wake distances [@flare2025].",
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
        "Pope's classic quality criterion for well-resolved LES requires resolving at least `80%` of total turbulent kinetic energy explicitly on the grid (`k <= k_c`), leaving at most `20%` to the subgrid model [@pope2000]. Raising $k_c$ above `90%` pushes toward wall-resolved LES where model sensitivity drops sharply at the cost of much finer meshes [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-lab18-bridge-2",
      slideId: "bridge-les-to-scaling",
      title: "Why Boundary Layers Dominate Wall-Bounded Turbulence Cost",
      category: "systems",
      formula:
        "y^+ = \\frac{y\\,u_\\tau}{\\nu}, \\qquad \\delta_\\nu = \\frac{\\nu}{u_\\tau} \\propto Re^{-0.9}",
      markdown:
        "In free shear flows (jets and wakes), large eddies scale with shear-layer thickness regardless of $Re$, keeping LES relatively affordable [@pope2000]. Near solid aircraft wings, however, energy-producing streaks scale with the microscopic viscous length $\\delta_\\nu = \\nu/u_\\tau$, forcing Wall-Resolved LES to pack nearly all of its $Re^{13/7}$ grid points inside the innermost `10%` of the boundary layer [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-lab18-step-2",
      slideId: "dns-to-rans-scaling",
      title: "Hybrid RANS-LES (DES) & Surrogate Acceleration",
      category: "systems",
      formula:
        "\\tilde{d}_{\\text{DES}} = \\min\\left(d_{\\text{wall}},\\; C_{\\text{DES}}\\Delta_{\\max}\\right)",
      markdown:
        "Because flight-Reynolds DNS (`> 10¹⁵` cells) will remain out of reach for routine wing design for decades, industrial CFD bridges the gap using Detached Eddy Simulation (`DES`), which runs cheap RANS inside attached boundary layers and switches to LES in massive separated wakes [@pope2000; @ferziger2020]. Neural operators trained on RANS/DES datasets further accelerate design sweeps by orders of magnitude [@geotransolver2025].",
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
        "On heavy-tailed fields, a single summary metric can mislead: Relative $L_2$ measures peak wake amplitude accuracy while `Log-MAE` measures accuracy across all eight decades including the `10⁻⁶` laminar floor [@geotransolver2025]. Always reporting both metrics alongside the trivial constant-mean null catches silent model collapse immediately.",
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
        "Even with a perfect loss function, a purely local GNN or stencil sitting five chord lengths behind a blade cannot infer how sharply the upstream blade deflected the wake centerline without global context [@geotransolver2025]. Global attention routing (`FLARE`, `GeoTransolver`) propagates upstream geometry tokens across the whole mesh in a single layer [@flare2025].",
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
        "The knee parameter $s$ sets the transition between linear behavior near zero and logarithmic compression in the heavy tail [@geotransolver2025]. Choosing $s$ near the lower physically meaningful threshold (for example, $s \\sim 10^{-3}$ to $10^{-2}$ for $\\nu_t/\\nu$) prevents machine-zero freestream noise from blowing up log gradients while compressing peaks smoothly.",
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
        "Enforcing physical realizability $\\nu_t \\ge 0$ via a soft loss penalty still allows small negative leaks out of distribution, which can crash a coupled CFD momentum solve [@pope2000; @geotransolver2025]. Architectural output clamping (`ReLU` or `softplus` after inverting `SignedLog1p`) guarantees exact non-negativity at every mesh cell while preserving smooth pre-clamp optimization in $z$-space [@flare2025].",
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
