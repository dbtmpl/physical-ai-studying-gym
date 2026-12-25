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
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  hasLayer,
  isDarkCanvasTheme,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  sampleTurbulenceAt,
  synthesizeTurbulenceField,
  type TurbulenceFieldResult,
  type TurbulenceModel
} from "../../sim/cfd";

export interface TurbulenceSim {
  probeNx: number;
  probeNy: number;
  shearNx: number;
  shearNy: number;
  eddyTime: number;
  showSpectrum: boolean;
  offscreen: HTMLCanvasElement | null;
  lastKey: string;
  cachedField: TurbulenceFieldResult | null;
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

function getLab13Layout(
  safe: SafeRect,
  state: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }
) {
  const outer = insetSafe(safe, 16);
  const showSpec = hasLayer(state, "spectrum");
  if (!showSpec) {
    return { outer, showSpec: false, vortBox: outer, specBox: null as SafeRect | null };
  }
  const panels = computeResponsiveTwoPanels(outer, true, true, {
    pad: 0,
    gap: outer.w < 460 ? 8 : 12,
    leftFrac: 0.56,
    topFrac: 0.52,
    minSideBySideW: 560
  });
  const vortBox: SafeRect = {
    ...panels.left,
    cx: panels.left.x + panels.left.w * 0.5,
    cy: panels.left.y + panels.left.h * 0.5,
    fullW: outer.fullW,
    fullH: outer.fullH
  };
  const specBox: SafeRect = {
    ...panels.right,
    cx: panels.right.x + panels.right.w * 0.5,
    cy: panels.right.y + panels.right.h * 0.5,
    fullW: outer.fullW,
    fullH: outer.fullH
  };
  return { outer, showSpec: true, vortBox, specBox };
}

function getField(sim: TurbulenceSim, params: LabParams): TurbulenceFieldResult {
  const model = String(params.model ?? "pbfm") as TurbulenceModel;
  const nfe = clamp(Math.round(Number(params.nfe ?? 4)), 1, 8);
  const lambdaPhys = clamp(Number(params.lambdaPhys ?? 1.2), 0, 2);
  const shearStrength = clamp(Number(params.shearStrength ?? 0.35), 0, 0.8);
  const tQuant = Math.round(sim.eddyTime * 60) / 60;
  const key = `${model}|${nfe}|${lambdaPhys.toFixed(2)}|${shearStrength.toFixed(
    2
  )}|${sim.shearNx.toFixed(3)}|${sim.shearNy.toFixed(3)}|${tQuant.toFixed(3)}`;

  if (sim.cachedField && sim.lastKey === key) {
    return sim.cachedField;
  }

  const field = synthesizeTurbulenceField({
    model,
    nfe,
    lambdaPhys,
    time: tQuant,
    shearCenter: [sim.shearNx, sim.shearNy],
    shearStrength,
    gridN: 36
  });
  sim.cachedField = field;
  sim.lastKey = key;
  return field;
}

function writeHeatmapToOffscreen(
  sim: TurbulenceSim,
  field: TurbulenceFieldResult
): HTMLCanvasElement | null {
  if (typeof document === "undefined") return null;
  if (!sim.offscreen) {
    sim.offscreen = document.createElement("canvas");
    sim.offscreen.width = field.gridN;
    sim.offscreen.height = field.gridN;
  }
  const offCtx = sim.offscreen.getContext("2d");
  if (!offCtx) return null;

  const N = field.gridN;
  const img = offCtx.createImageData(N, N);
  const data = img.data;

  // Diverging Blue -> Neutral Base -> Orange-Red (dark-mode aware)
  const isDark = isDarkCanvasTheme();
  const baseR = isDark ? 18 : 250;
  const baseG = isDark ? 24 : 251;
  const baseB = isDark ? 38 : 253;
  const negR = isDark ? 96 : 42;
  const negG = isDark ? 165 : 120;
  const negB = isDark ? 250 : 214;
  const posR = isDark ? 251 : 235;
  const posG = isDark ? 146 : 104;
  const posB = isDark ? 60 : 52;
  const scale = 7.5;
  for (let i = 0; i < N * N; i++) {
    const t = clamp(field.vorticity[i] / scale, -1, 1);
    let r: number;
    let g: number;
    let b: number;
    if (t < 0) {
      const u = Math.pow(-t, 0.85);
      r = Math.round(baseR + (negR - baseR) * u);
      g = Math.round(baseG + (negG - baseG) * u);
      b = Math.round(baseB + (negB - baseB) * u);
    } else {
      const u = Math.pow(t, 0.85);
      r = Math.round(baseR + (posR - baseR) * u);
      g = Math.round(baseG + (posG - baseG) * u);
      b = Math.round(baseB + (posB - baseB) * u);
    }
    const p = i * 4;
    data[p] = r;
    data[p + 1] = g;
    data[p + 2] = b;
    data[p + 3] = 255;
  }
  offCtx.putImageData(img, 0, 0);
  return sim.offscreen;
}

const Lab13Inspector: React.FC<LabInspectorProps<TurbulenceSim>> = ({
  sim,
  params
}) => {
  const model = String(params.model ?? "pbfm") as TurbulenceModel;
  const field = getField(sim, params);

  const W = 264;
  const H = 142;
  const padL = 32;
  const padR = 12;
  const padT = 14;
  const padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const logKMin = Math.log10(1);
  const logKMax = Math.log10(14);
  const logEMin = -2.8;
  const logEMax = 0.5;

  const xOfK = (k: number) =>
    padL + ((Math.log10(k) - logKMin) / (logKMax - logKMin)) * pw;
  const yOfE = (e: number) => {
    const le = clamp(Math.log10(Math.max(1e-5, e)), logEMin, logEMax);
    return padT + ph - ((le - logEMin) / (logEMax - logEMin)) * ph;
  };

  const refPts = field.kBins
    .map((k, i) => `${xOfK(k).toFixed(1)},${yOfE(field.kolmogorovRef[i]).toFixed(1)}`)
    .join(" ");
  const modPts = field.kBins
    .map((k, i) => `${xOfK(k).toFixed(1)},${yOfE(field.energySpectrum[i]).toFixed(1)}`)
    .join(" ");

  const modelColor =
    model === "dns"
      ? PALETTE.ink
      : model === "mse"
      ? PALETTE.red
      : model === "fm_raw"
      ? PALETTE.amber
      : PALETTE.green;

  const slopeErr = Math.abs(field.spectralSlope - -5 / 3);
  const divBad = field.divL2 > 0.04;

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      "Log-Log Energy Spectrum E(k) vs k"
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
      // Grid axes
      React.createElement("line", {
        x1: padL,
        y1: padT + ph,
        x2: padL + pw,
        y2: padT + ph,
        stroke: PALETTE.line,
        strokeWidth: 1
      }),
      React.createElement("line", {
        x1: padL,
        y1: padT,
        x2: padL,
        y2: padT + ph,
        stroke: PALETTE.line,
        strokeWidth: 1
      }),
      // Kolmogorov -5/3 reference line
      React.createElement("polyline", {
        points: refPts,
        fill: "none",
        stroke: PALETTE.mute,
        strokeWidth: 1.6,
        strokeDasharray: "4 3"
      }),
      // Active model spectrum
      React.createElement("polyline", {
        points: modPts,
        fill: "none",
        stroke: modelColor,
        strokeWidth: 2.2
      }),
      // Labels
      React.createElement(
        "text",
        {
          x: padL + pw - 2,
          y: padT + 10,
          textAnchor: "end",
          fontSize: "8.5",
          fill: PALETTE.mute,
          fontFamily: "ui-monospace, monospace"
        },
        "--- K41 k^(-5/3)"
      ),
      [1, 2, 5, 10, 14].map((k) =>
        React.createElement(
          "text",
          {
            key: k,
            x: xOfK(k),
            y: H - 6,
            textAnchor: "middle",
            fontSize: "8.5",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          `k=${k}`
        )
      ),
      [-2, -1, 0].map((le) =>
        React.createElement(
          "text",
          {
            key: le,
            x: padL - 4,
            y: yOfE(Math.pow(10, le)) + 3,
            textAnchor: "end",
            fontSize: "8.5",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          `10^${le}`
        )
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          display: "grid",
          gridTemplateColumns: "1fr 1fr",
          gap: "6px",
          fontSize: "10.5px",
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
            border: `1px solid ${slopeErr < 0.25 ? PALETTE.green : PALETTE.red}55`,
            color: slopeErr < 0.25 ? PALETTE.green : PALETTE.red
          }
        },
        `Slope: ${field.spectralSlope.toFixed(2)} (ref -1.67)`
      ),
      React.createElement(
        "div",
        {
          style: {
            padding: "5px 7px",
            borderRadius: "6px",
            background: "#f8fafc",
            border: `1px solid ${divBad ? PALETTE.red : PALETTE.green}55`,
            color: divBad ? PALETTE.red : PALETTE.green
          }
        },
        `||∇·u||₂: ${field.divL2.toFixed(3)}`
      )
    ),
    React.createElement(
      "div",
      {
        style: {
          padding: "4px 7px",
          borderRadius: "6px",
          background: "#f8fafc",
          border: `1px solid ${PALETTE.line}`,
          fontSize: "9.5px",
          color: PALETTE.sub,
          fontFamily: "ui-monospace, monospace",
          display: "flex",
          justifyContent: "space-between"
        }
      },
      React.createElement("span", null, "Parseval (2D DFT):"),
      React.createElement(
        "b",
        { style: { color: PALETTE.blue } },
        `∑|u|²/N²=${field.totalFieldEnergy.toFixed(3)} = ∑E(k)=${field.totalSpectralEnergy.toFixed(3)}`
      )
    )
  );
};

export const lab13GenerativeTurbulence: LabDefinition<TurbulenceSim> = {
  slug: "generative-turbulence-pbfm",
  code: "1.3",
  pillarId: "pillar1",
  title: "Generative Turbulence & PBFM Spectra",
  shortTitle: "PBFM Turbulence",
  subtitle:
    "Compare Kolmogorov -5/3 cascades across DNS, MSE spectral collapse, unconstrained Flow Matching, and divergence-free Physics-Based Flow Matching (PBFM).",
  tags: ["ML Architecture", "Physics Theory", "2026 Frontier"],
  previewKind: "spectral",
  controlsSummary:
    "Drag the Vorticity Probe and Shear Eddy Injector across the 2D vorticity field; compare NFE and PDE guidance.",
  landmarkPapers: ["pope2000", "pbfm2026", "gencfd2024", "cfo2025"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-blur-problem",
      kicker: "Turbulent Cascades",
      title: "Why AI Turbulence Predictors Blur Fine Eddies",
      body: "Weather fronts, airplane wakes, and ocean plumes are filled with swirling chaotic eddies across every scale. Standard deterministic AI models play it safe when eddies drift unpredictably, averaging sharp swirls into useless gray mush. On screen is a **Direct Numerical Simulation (DNS)** slice (exact Navier-Stokes reference) plotting fluid **vorticity** `ω = ∂v/∂x − ∂u/∂y` (local spin rate in `s⁻¹`: orange clockwise, blue counterclockwise) with black velocity arrows. Good generative turbulence models must preserve crisp multi-scale eddies *and* zero mass leak.",
      callout: "Orange and blue patches show counter-rotating turbulent eddies; black arrows trace local velocity vectors.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity"],
      focusHandles: [],
      hudIndices: [0, 3],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-2-k41-spectrum",
      kicker: "Energy Spectra",
      title: "Reading E(k) Cascades and 2D vs. 3D Slopes",
      body: "Now look at the log-log **energy spectrum `E(k)`** paired on the right (where power laws draw as straight lines against **wavenumber `k`**: small `k` = wide eddies, large `k` = tiny eddies). In 3D **Kolmogorov (K41)** turbulence, **vortex stretching** splits wide eddies across an **inertial subrange** at `E(k) ∝ k^(−5/3)`, while **Parseval's identity** guarantees spatial energy `∑|u|²/N²` equals `∑E(k)`. Real 2D turbulence conserves **enstrophy** and follows a steeper `k⁻³` slope because vortex stretching vanishes in 2D; here our 2D synthetic slice is tuned to the classic 3D `k⁻⁵/³` benchmark so you can practice reading K41 spectral collapse.",
      callout: "Healthy cascades hug the dashed K41 line (slope −1.67) cleanly across wavenumbers k = 1 to 14.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-3-mse-collapse",
      kicker: "Spectral Collapse",
      title: "Why Deterministic MSE Loss Blurs Small Eddies",
      body: "Chaotic high-`k` eddies shift phase unpredictably. A deterministic network trained with **Mean-Squared Error (MSE)** predicts the **conditional mean `E[u_{t+Δt} | u_t]`**, averaging all plausible shifted swirl positions together into blurry gray mush! On the `E(k)` spectrum, that averaging artifact carves out the shaded red gap plunging far beneath the dashed `K41` line for `k > 4`.",
      callout: "The plunging red tail at high k signals MSE spectral collapse: sharp small-scale eddies have been averaged away.",
      presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-4-fm-div",
      kicker: "Generative Transport",
      title: "Flow Matching Recovers Eddies but Leaks Divergence",
      body: "Real incompressible fluids strictly conserve volume (`∇·u = ∂u/∂x + ∂v/∂y = 0`, zero outward leak). **Flow Matching (FM)** integrates a learned ODE velocity `dx/dt = v_θ(x, t)` from **Gaussian noise** to one sharp snapshot in just a few **NFE** (Neural Function Evaluations = solver steps). Even at `2 NFE`, crisp high-`k` eddies return! Yet coarse few-step ODE stepping leaves a numerical volume leak measured by RMS divergence `||∇·u||₂ > 0` (amber pill).",
      callout: "Check the amber pill: unconstrained 2-NFE Flow Matching recovers sharp eddies yet violates ∇·u = 0.",
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    },
    {
      id: "intro-5-pbfm",
      kicker: "Physics-Constrained Flows",
      title: "Helmholtz-Hodge, Leray Projection, PBFM, and CFO",
      body: "By the **Helmholtz-Hodge** theorem, any velocity field splits into pure divergence-free swirls plus a curl-free leak. **Physics-Based Flow Matching (PBFM)** couples PDE residual guidance (`λ`) with **Leray projection `P u = u − ∇Δ⁻¹(∇·u)`**, using the inverse Laplacian `Δ⁻¹` (pressure Poisson solve) to strip out the fake divergence leak without blurring eddies, whereas **Continuous Flow Operators (CFO)** couple autoregressive PDE stepping directly with continuous probability-flow transport.",
      callout: "Green PBFM achieves both goals simultaneously at 2 NFE: full −5/3 turbulent cascade and zero divergence leak.",
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 1.4, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    model: "pbfm",
    nfe: 3,
    lambdaPhys: 1.2,
    shearStrength: 0.35
  },
  controls: [
    {
      kind: "segment",
      key: "model",
      label: "Turbulence Generator",
      options: [
        { value: "dns", label: "DNS" },
        { value: "mse", label: "MSE" },
        { value: "fm_raw", label: "Flow Match" },
        { value: "pbfm", label: "PBFM" }
      ]
    },
    {
      kind: "slider",
      key: "nfe",
      label: "Flow Steps (NFE)",
      min: 1,
      max: 8,
      step: 1,
      visibleWhen: (p) => p.model === "fm_raw" || p.model === "pbfm"
    },
    {
      kind: "slider",
      key: "lambdaPhys",
      label: "PDE / Leray Guidance (λ)",
      min: 0,
      max: 2,
      step: 0.1,
      format: (v) => v.toFixed(1),
      visibleWhen: (p) => p.model === "pbfm"
    },
    {
      kind: "slider",
      key: "shearStrength",
      label: "Shear Eddy Forcing",
      min: 0,
      max: 0.8,
      step: 0.05,
      format: (v) => v.toFixed(2)
    }
  ],
  presets: [
    {
      id: "dns-k41",
      label: "DNS Reference (K41 -5/3)",
      description: "Exact divergence-free multi-scale eddies following E(k) ∝ k^(-5/3).",
      params: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 }
    },
    {
      id: "mse-collapse",
      label: "MSE Spectral Collapse",
      description: "Deterministic L2 expectation blurs high-k eddies into mush.",
      params: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 }
    },
    {
      id: "fm-unconstrained",
      label: "Raw Flow Matching (2 NFE)",
      description: "Low-step unconstrained FM leaks divergence ||∇·u|| > 0.",
      params: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 }
    },
    {
      id: "pbfm-2nfe",
      label: "PBFM (2 NFE + Leray)",
      description: "ICLR 2026 Physics-Based Flow Matching recovers -5/3 at 2 steps.",
      params: { model: "pbfm", nfe: 2, lambdaPhys: 1.4, shearStrength: 0.35 }
    }
  ],
  steps: [
    {
      id: "kolmogorov-cascade",
      title: "3D K41 (-5/3) vs 2D Kraichnan (-3) Cascades",
      body:
        "Start with the reference DNS vorticity field `ω(x, y)` paired with its `E(k)` spectrum (the `Spectral Slope` readout fits `k = 2..14`: `-1.67` marks a healthy K41 cascade, whereas `-2.8` signals blurred small eddies). Dragging the **Shear Eddy** handle injects a large low-`k` swirl into the field, raising **Parseval** energy identically in real space and Fourier shells. Raise **Shear Eddy Forcing** to `≥ 0.25` and watch both panels respond.",
      tryPrompt:
        "Raise **Shear Eddy Forcing** to ≥ 0.25 and drag the **Shear Eddy** handle to inject a large low-k swirl while watching `E(k)` and Parseval energy update.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.0 },
      visibleControls: ["shearStrength"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["shear"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.52, ny: 0.50 },
      goal: {
        prompt: "Raise **Shear Eddy Forcing** to ≥ 0.25 to inject a large eddy and observe Parseval energy conserve across space and DFT shells.",
        check: (_sim, params) => Number(params.shearStrength ?? 0) >= 0.25,
        progressText: (sim, params) => {
          const s = Number(params.shearStrength ?? 0);
          const f = getField(sim, params);
          return `Shear=${s.toFixed(2)} (target ≥ 0.25) · Parseval ∑E(k)=${f.totalSpectralEnergy.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Injecting a shear eddy raises total energy identically in real-space velocity and Fourier wavenumber shells (Parseval's theorem). Turbulence distributes energy across all scales, so generative surrogates must preserve the full multi-scale cascade rather than only smooth large eddies.",
      takeaway:
        "Turbulent cascades distribute kinetic energy across wavenumbers while satisfying Parseval's energy identity identically in space and Fourier shells.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "E(k) = C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}, \\qquad \\frac{1}{N^2}\\sum_{i,j}|\\mathbf{u}_{ij}|^2 = \\sum_{\\mathbf{k}}|\\hat{\\mathbf{u}}(\\mathbf{k})|^2",
        note:
          "3D vortex stretching drives a forward $k^{-5/3}$ cascade, whereas 2D enstrophy conservation yields Kraichnan's dual $k^{-5/3}$ / $k^{-3}$ cascade [@pope2000].",
        citations: ["pope2000"]
      }
    },
    {
      id: "mse-spectral-collapse",
      title: "Why MSE Causes Spectral Collapse",
      bridgePages: [
        {
          id: "bridge-dns-to-mse",
          kicker: "Concept Bridge",
          title: "Why Averaging Uncertain Eddy Phases Cancels Small Swirls",
          body: "Step 1 injected a single eddy into exact DNS. Now imagine predicting a chaotic vortex 10 steps ahead: two plausible future frames have the same sharp tiny eddy shifted half a swirl apart (+ω here, −ω there). A deterministic network trained with **MSE** outputs their **conditional mean `E[u_{t+Δt} | u_t]`**, canceling `+ω` and `−ω` to zero! Notice how MSE keeps large `k = 1..3` structure yet collapses high `k > 4` into gray mush.",
          callout: "Drag the Vorticity Probe across the blurred MSE field to inspect local spin ω and divergence ∇·u.",
          presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Now inspect the deterministic **MSE** model: because chaotic small vortices drift out of phase, MSE outputs the conditional mean over plausible swirl positions, canceling high-`k` oscillations into gray blur! Drag **Vorticity Probe** across the smoothed eddies and watch the red `E(k)` tail plunge below the dashed `K41` line for `k > 4`, then answer the check.",
      tryPrompt:
        "Drag **Vorticity Probe** across the blurred field, inspect the collapsed red `E(k)` tail, and answer the check.",
      presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleControls: ["model"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      microCheck: {
        question:
          "Why does training a deterministic surrogate with MSE loss attenuate high-wavenumber turbulence modes?",
        options: [
          "MSE predicts the conditional mean over uncertain eddy phases, canceling high-k oscillations",
          "MSE enforces exact Leray divergence-free projection at every layer",
          "MSE amplifies Kolmogorov energy at $k > 10$ exponentially",
          "MSE deletes all low-wavenumber k = 1 background flow automatically"
        ],
        correctIndex: 0,
        hint: "Look at the red curve dropping steeply below the dashed K41 line at k > 4 as small eddies blur into gray.",
        explanation:
          "Because chaotic small-scale eddy phases are unpredictable over long horizons, the conditional mean averages out positive and negative phases, killing high-k energy."
      },
      whyExplanation:
        "When exact small-eddy phases are chaotic, MSE regression minimizes error by averaging opposite swirls together, erasing fine-scale energy and collapsing the high-wavenumber spectrum. Generative models draw sharp individual realizations instead of blurry averages.",
      takeaway:
        "Deterministic MSE surrogates average uncertain small-scale eddy phases, blurring fine vortices and collapsing the high-k energy spectrum.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\hat{u}_{\\text{MSE}} = \\mathbb{E}[u_{t+\\Delta t} \\mid u_t] \\implies E_{\\text{MSE}}(k) \\ll C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}\\;\\;(k > 4)",
        note:
          "Phase uncertainty grows with wavenumber $k$, causing ensemble-mean attenuation across the inertial subrange.",
        citations: ["pope2000"]
      }
    },
    {
      id: "fm-divergence",
      title: "Unconstrained Flow vs Divergence Error",
      bridgePages: [
        {
          id: "bridge-mse-to-fm",
          kicker: "Concept Bridge",
          title: "Sampling Sharp Eddies With Flow Matching (and the ∇·u Leak)",
          body: "Step 2 showed deterministic MSE blurs small eddies away. Generative **Flow Matching (FM)** solves that by integrating a learned ODE velocity field `dx/dt = v_θ(x, t)` over **NFE** (Neural Function Evaluations = solver steps) to map Gaussian noise into one crisp eddy snapshot. The catch: taking only 2 unconstrained ODE steps leaves discretization drift that violates incompressibility, leaking non-zero RMS divergence `||∇·u||₂ > 0` across cells.",
          callout: "Raise NFE to shrink ODE step drift, though Step 4 solves the leak even at 2 NFE via Leray projection.",
          presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "In unconstrained **Flow Matching** at `2 NFE`, sharp vortices reappear along the `−5/3` cascade, yet check the amber pill: `||∇·u||₂ > 0` (root-mean-square divergence across all grid cells) flags a **numerical volume leak** from coarse ODE stepping. Increase **Flow Steps (NFE)** to `≥ 5` (or move **Vorticity Probe**) to watch finer ODE integration shrink `||∇·u||₂`.",
      tryPrompt:
        "Increase **Flow Steps (NFE)** to ≥ 5 (or move **Vorticity Probe**) to see how finer ODE integration shrinks divergence leakage.",
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleControls: ["nfe", "model"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise **Flow Steps (NFE)** to ≥ 5 to shrink raw unconstrained Flow Matching divergence error.",
        check: (_sim, params) => Number(params.nfe ?? 2) >= 5,
        progressText: (sim, params) => {
          const nfe = clamp(Math.round(Number(params.nfe ?? 2)), 1, 8);
          const f = getField(sim, params);
          return `NFE = ${nfe} (target ≥ 5) · ||∇·u||₂ = ${f.divL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "Flow Matching restores sharp turbulent eddies across the inertial subrange, yet few-step ODE integration drifts off the divergence-free manifold without physics projection. Raising NFE shrinks integration error at the cost of extra neural evaluations per timestep.",
      takeaway:
        "Unconstrained generative flow recovers sharp eddies over MSE, yet low-step integration leaves non-zero divergence error.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\frac{dx_t}{dt} = v_\\theta(x_t, t \\mid u_0), \\qquad \\|\\nabla\\cdot\\hat{\\mathbf{u}}_{\\text{raw}}\\|_2 > 0\\;\\;(\\text{low NFE})",
        note:
          "**GenCFD** [@gencfd2024] samples sharp turbulent statistics via probability-flow transport, but discrete few-step ODE integration leaks compressible error without projection.",
        citations: ["gencfd2024"]
      }
    },
    {
      id: "pbfm-cfo",
      title: "PBFM & CFO: 1–4 NFE Physics Flow",
      bridgePages: [
        {
          id: "bridge-fm-to-pbfm",
          kicker: "Concept Bridge",
          title: "Helmholtz-Hodge Split and Inverse-Laplacian Leray Projection",
          body: "Step 3 fixed leaks slowly by burning extra NFE steps. By the **Helmholtz-Hodge decomposition**, any discrete field splits orthogonally into pure divergence-free swirls plus a curl-free outward leak `∇p`. **Leray projection `P u = u − ∇Δ⁻¹(∇·u)`** runs a fast Poisson solve (`Δ⁻¹`, inverse Laplacian) on `∇·u` to erase ONLY the fake leak without smearing eddies. **PBFM** pairs that projection with PDE residual weight `λ` at 2 NFE, while **CFO** embeds continuous operator time-stepping directly inside the flow.",
          callout: "Sweep λ ≥ 1.0 to drive ||∇·u||₂ to zero while holding the green E(k) curve right on K41 −5/3.",
          presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Now test **PBFM** at just `2 NFE`. At `λ = 0`, divergence leaks just like raw Flow Matching. Raising **PDE / Leray Guidance (λ)** activates the Helmholtz-Hodge `Δ⁻¹` pressure correction (`P u = u − ∇Δ⁻¹(∇·u)`) and PDE residual alignment (similar in spirit to continuous **CFO** operators). Sweep `λ ≥ 1.0` to drive `||∇·u||₂` to zero while preserving `−5/3`.",
      tryPrompt:
        "Sweep **PDE / Leray Guidance (λ)** from `0.0` up to ≥ 1.0 to watch `||∇·u||₂` collapse to zero at 2 NFE.",
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleControls: ["lambdaPhys", "nfe"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Raise **PDE / Leray Guidance (λ)** to ≥ 1.0 to project out divergence and preserve the K41 -5/3 spectrum at 2 NFE.",
        check: (sim, params) =>
          Number(params.lambdaPhys ?? 0) >= 1.0 && getField(sim, params).divL2 < 0.01,
        progressText: (sim, params) => {
          const lam = Number(params.lambdaPhys ?? 0);
          const f = getField(sim, params);
          return `λ = ${lam.toFixed(1)} (target ≥ 1.0) · ||∇·u||₂ = ${f.divL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "PBFM couples PDE residual guidance with Leray projection to strip out compressible divergence even at 2 NFE, keeping eddies razor-sharp across Kolmogorov scales while respecting ∇·u = 0 strictly.",
      takeaway:
        "PBFM combines PDE residual guidance with Leray projection to enforce ∇·u = 0 and K41 -5/3 spectra in 2 NFE.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\mathcal{L}_{\\text{PBFM}} = \\mathbb{E}\\big[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|^2 + \\lambda\\,\\|\\mathcal{R}(\\hat{x}_1)\\|^2\\big], \\quad \\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})",
        note:
          "**PBFM** [@pbfm2026] and **CFO** [@cfo2025] enforce divergence-free manifolds and continuous operator consistency in 2–4 NFE.",
        citations: ["pbfm2026", "cfo2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab13-q1-k41-slope",
      title: "3D K41 vs 2D Kraichnan Energy Cascades",
      question:
        "On the log-log turbulent energy spectrum E(k), what theoretical slope defines the 3D Kolmogorov K41 inertial subrange (and why does 2D differ)?",
      options: [
        "k^(+5/3) because tiny eddies carry more energy than large eddies",
        "k^(−5/3) in 3D from forward energy cascade; 2D conserves enstrophy too, producing a steeper k^(−3) forward enstrophy range",
        "Flat k⁰ white noise across all wavenumbers",
        "Vertical drop to zero at wavenumber k = 2"
      ],
      correctIndex: 1,
      hint: "Compare the slope of the dashed reference curve in the E(k) spectrum panel.",
      explanation:
        "In 3D turbulence, vortex stretching transfers energy from large eddies down to tiny dissipative scales at E(k) ~ k^(−5/3). In 2D flows, vortex stretching vanishes and enstrophy conservation drives a steeper k^(−3) forward cascade alongside an inverse k^(−5/3) energy cascade.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q2-parseval",
      title: "Verifying Turbulence Spectra With Parseval",
      question:
        "What does Parseval's identity verify between the spatial velocity grid and the discrete Fourier energy spectrum E(k)?",
      options: [
        "That vorticity ω equals exactly zero everywhere inside the box",
        "That 2-NFE Flow Matching runs faster than deterministic MSE",
        "That mean squared velocity in real space (∑|u|²/N²) equals total energy summed across all Fourier shells (∑E(k))",
        "That divergence ||∇·u||₂ equals the Kolmogorov constant C_K"
      ],
      correctIndex: 2,
      hint: "Read the Parseval pill readout inside the vorticity panel frame.",
      explanation:
        "Parseval's theorem guarantees the Fourier transform preserves inner products and total kinetic energy identically between real space and spectral shells, making it a rock-solid normalization sanity check for turbulence spectra.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q3-mse-diagnostic",
      title: "Recognizing MSE Spectral Collapse on E(k)",
      question:
        "Which visual signature on the log-log E(k) chart exposes a blurry deterministic MSE surrogate even when its large-scale flow looks reasonable?",
      options: [
        "A horizontal plateau above the K41 slope at k = 16",
        "Identical match to DNS across every wavenumber from k = 1 to 16",
        "A spike at k = 1 only while k > 4 climbs upward",
        "Good match at low k (large eddies) paired with a plunging tail far below the dashed −5/3 line at high k (fine swirls erased)"
      ],
      correctIndex: 3,
      hint: "Compare left side (low k) versus right side (high k) of the red MSE curve.",
      explanation:
        "Large background flow is predictable so MSE captures low k well. High-k swirling eddies shift phase chaotically, so taking the conditional mean cancels them out and collapses the right tail of E(k) beneath K41.",
      presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q4-nfe-vs-leray",
      title: "Fixing Divergence Without Blowing Up NFE",
      question:
        "Raw Flow Matching at 2 NFE draws sharp eddies yet leaks divergence (||∇·u||₂ > 0). How does PBFM eliminate that leak without using 50 slow ODE steps?",
      options: [
        "By combining PDE residual guidance λ with Leray projection u − ∇Δ⁻¹(∇·u) to remove compressible error while keeping vortices sharp",
        "By replacing Flow Matching with pixelwise MSE averaging",
        "By blurring the output with a strong Gaussian filter after step 2",
        "By setting vorticity ω equal to zero everywhere"
      ],
      correctIndex: 0,
      hint: "Recall what operator P u = u − ∇Δ⁻¹(∇·u) removes versus what it leaves untouched.",
      explanation:
        "Leray projection is an orthogonal Helmholtz-Hodge filter that subtracts only the curl-free compressible leak (∇·u) while leaving rotational turbulent eddies completely unblurred, enabling exact conservation at just 2 to 4 NFE.",
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 1.4, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [1, 2]
    },
    {
      id: "lab13-q5-divergence-risk",
      title: "Why Non-Zero Divergence Matters in CFD",
      question:
        "Why is a small non-zero divergence leak ||∇·u||₂ > 0 unacceptable when rolling out incompressible turbulent flows over many timesteps?",
      options: [
        "Because ∇·u > 0 simply lowers GPU memory usage",
        "Because ∇·u ≠ 0 secretly creates or deletes fluid mass locally, corrupting pressure coupling and destabilizing multi-step rollouts",
        "Because incompressible air automatically turns into a rigid solid when ∇·u > 0",
        "Because Leray projection adds artificial viscosity proportional to k³"
      ],
      correctIndex: 1,
      hint: "By Gauss's divergence theorem, non-zero ∇·u means net fluid is artificially appearing or vanishing inside each grid cell.",
      explanation:
        "In incompressible Navier-Stokes, ∇·u = 0 enforces local mass conservation at every point. Even minor divergence errors feed spurious sources into the pressure field and compound rapidly over autoregressive rollouts.",
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "k41-subrange",
      title: "3D Kolmogorov K41 (-5/3) vs 2D Kraichnan (-3 / -5/3)",
      category: "theory",
      formula: "E_{\\text{3D}}(k) = C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}, \\qquad E_{\\text{2D}}(k) \\sim \\begin{cases} k^{-5/3} & \\text{(inverse energy)} \\\\ k^{-3} & \\text{(forward enstrophy)} \\end{cases}",
      markdown:
        "In 3D Navier-Stokes, vortex stretching $\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u}$ transfers kinetic energy forward from integral scales down to dissipation at $k^{-5/3}$ [@pope2000]. In 2D flows, enstrophy conservation blocks forward energy transfer, creating Kraichnan's $k^{-3}$ forward enstrophy cascade and $k^{-5/3}$ inverse energy cascade. Our 2D DFT spectrum satisfies Parseval's theorem identically against the spatial velocity field.",
      citations: ["pope2000"]
    },
    {
      id: "pbfm-leray",
      title: "PBFM Objective & Leray Projection",
      category: "architecture",
      formula:
        "\\mathcal{L}_{\\text{PBFM}} = \\mathbb{E}\\big[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|^2 + \\lambda\\,\\|\\mathcal{R}(\\hat{x}_1)\\|^2\\big], \\quad \\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})",
      markdown:
        "**Physics-Based Flow Matching (PBFM)** [@pbfm2026] avoids conflicting gradient competition between flow matching and PDE loss via temporal unrolling and orthogonal residual alignment, paired with **Leray projection** onto divergence-free vector fields so sharp turbulent samples respect conservation laws at few NFE.",
      citations: ["pbfm2026"]
    },
    {
      id: "gencfd-cfo",
      title: "GenCFD & CFO Continuous Flow Operators",
      category: "architecture",
      formula: "\\frac{dx_t}{dt} = v_\\theta(x_t, t \\mid u_0), \\qquad t \\in [0, 1]",
      markdown:
        "**GenCFD** [@gencfd2024] pioneered conditional score-based diffusion for 3D turbulent statistics across multi-scale eddies, while **Continuous Flow Operators (CFO)** [@cfo2025] unify autoregressive neural PDE time-stepping with probability-flow ODE transport for fast, calibrated turbulent rollouts.",
      citations: ["gencfd2024", "cfo2025"]
    }
  ],
  initSim: () => ({
    probeNx: 0.36,
    probeNy: 0.42,
    shearNx: 0.62,
    shearNy: 0.54,
    eddyTime: 0,
    showSpectrum: true,
    offscreen: null,
    lastKey: "",
    cachedField: null
  }),
  stepSim: (sim, dt) => {
    sim.eddyTime = (sim.eddyTime + dt * 0.8) % 1000;
  },
  resetSim: (sim) => {
    sim.probeNx = 0.36;
    sim.probeNy = 0.42;
    sim.shearNx = 0.62;
    sim.shearNy = 0.54;
    sim.eddyTime = 0;
    sim.lastKey = "";
    sim.cachedField = null;
  },
  getHud: (sim, params) => {
    const model = String(params.model ?? "pbfm") as TurbulenceModel;
    const nfe = clamp(Math.round(Number(params.nfe ?? 3)), 1, 8);
    const field = getField(sim, params);
    const probe = sampleTurbulenceAt(field, sim.probeNx, sim.probeNy);
    const slopeOk = Math.abs(field.spectralSlope - -5 / 3) < 0.28;

    return [
      {
        label: "Generator",
        value:
          model === "dns"
            ? "DNS (Ref)"
            : model === "mse"
            ? "MSE Mean"
            : model === "fm_raw"
            ? `FM (${nfe} NFE)`
            : `PBFM (${nfe} NFE)`,
        tone: model === "mse" ? "red" : model === "fm_raw" ? "amber" : "green"
      },
      {
        label: "Spectral Slope",
        value: field.spectralSlope.toFixed(2),
        tone: slopeOk ? "green" : "red"
      },
      {
        label: "||∇·u||₂",
        value: field.divL2.toFixed(3),
        tone: field.divL2 > 0.04 ? "red" : "green"
      },
      {
        label: "Probe ω",
        value: probe.omega.toFixed(1),
        unit: "s⁻¹",
        tone: probe.omega >= 0 ? "orange" : "blue"
      }
    ];
  },
  getHandles: (safe, state) => {
    const layout = getLab13Layout(safe, state);
    state.sim.showSpectrum = layout.showSpec;
    const headerH = layout.vortBox.h < 148 ? 22 : layout.vortBox.w < 460 ? 30 : 34;
    const pad = layout.vortBox.h < 148 || layout.vortBox.w < 460 ? 10 : 12;
    const innerX = layout.vortBox.x + pad;
    const innerY = layout.vortBox.y + headerH;
    const innerW = Math.max(40, layout.vortBox.w - pad * 2);
    const innerH = Math.max(40, layout.vortBox.h - headerH - pad);

    const handles: DragHandle[] = [
      {
        id: "probe",
        x: innerX + state.sim.probeNx * innerW,
        y: innerY + state.sim.probeNy * innerH,
        radius: 9,
        label: "Vorticity Probe"
      },
      {
        id: "shear",
        x: innerX + state.sim.shearNx * innerW,
        y: innerY + state.sim.shearNy * innerH,
        radius: 8,
        label: "Shear Eddy"
      }
    ];
    return handles.filter((h) => isHandleFocused(state, h.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const layout = getLab13Layout(ctx.safe, {
      mode: "guided",
      visibleLayers: sim.showSpectrum ? ["vorticity", "spectrum"] : ["vorticity"]
    });
    const headerH = layout.vortBox.h < 148 ? 22 : layout.vortBox.w < 460 ? 30 : 34;
    const pad = layout.vortBox.h < 148 || layout.vortBox.w < 460 ? 10 : 12;
    const innerX = layout.vortBox.x + pad;
    const innerY = layout.vortBox.y + headerH;
    const innerW = Math.max(40, layout.vortBox.w - pad * 2);
    const innerH = Math.max(40, layout.vortBox.h - headerH - pad);
    const nx = clamp((ctx.x - innerX) / innerW, 0.08, 0.92);
    const ny = clamp((ctx.y - innerY) / innerH, 0.1, 0.9);
    if (handleId === "probe") {
      sim.probeNx = nx;
      sim.probeNy = ny;
    } else if (handleId === "shear") {
      sim.shearNx = nx;
      sim.shearNy = ny;
    }
  },
  draw: (ctx, safe, state) => {
    const model = String(state.params.model ?? "pbfm") as TurbulenceModel;
    const nfe = clamp(Math.round(Number(state.params.nfe ?? 3)), 1, 8);
    const field = getField(state.sim, state.params);
    const layout = getLab13Layout(safe, state);
    state.sim.showSpectrum = layout.showSpec;

    const accent =
      model === "dns"
        ? PALETTE.ink
        : model === "mse"
        ? PALETTE.red
        : model === "fm_raw"
        ? PALETTE.amber
        : PALETTE.green;

    const modelSub =
      model === "dns"
        ? "DNS"
        : model === "mse"
        ? "MSE"
        : model === "fm_raw"
        ? "Flow Match"
        : "PBFM";

    const inner = drawPanelFrame(
      ctx,
      layout.vortBox.x,
      layout.vortBox.y,
      layout.vortBox.w,
      layout.vortBox.h,
      "2D Turbulent Vorticity ω(x, y)",
      layout.showSpec
        ? `${modelSub} · ||∇·u||₂=${field.divL2.toFixed(3)}`
        : `Parseval ∑|u|²/N²=${field.totalFieldEnergy.toFixed(3)} = ∑E(k)=${field.totalSpectralEnergy.toFixed(3)}`,
      accent
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(inner.x, inner.y, inner.w, inner.h);
    ctx.clip();

    // Smooth upscaled vorticity heatmap
    const offCanvas = writeHeatmapToOffscreen(state.sim, field);
    if (offCanvas) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(offCanvas, inner.x, inner.y, inner.w, inner.h);
      ctx.restore();
    }

    // Subtle crisp velocity vector arrows on 10x7 lattice
    const cols = 10;
    const rows = 7;
    const vecScale = Math.min(inner.w / cols, inner.h / rows) * 0.24;
    for (let r = 0; r < rows; r++) {
      const ny = (r + 0.5) / rows;
      for (let c = 0; c < cols; c++) {
        const nx = (c + 0.5) / cols;
        const s = sampleTurbulenceAt(field, nx, ny);
        const px = inner.x + nx * inner.w;
        const py = inner.y + ny * inner.h;
        const dx = clamp(s.ux * vecScale, -16, 16);
        const dy = clamp(s.uy * vecScale, -16, 16);
        if (Math.hypot(dx, dy) > 1.8) {
          drawArrow(ctx, px - dx * 0.5, py - dy * 0.5, px + dx * 0.5, py + dy * 0.5, {
            color: PALETTE.ink,
            lineWidth: 1.15,
            headLen: 4.5,
            alpha: 0.42
          });
        }
      }
    }

    // Probe telemetry pill at bottom-left + model badge at bottom-right
    const probe = sampleTurbulenceAt(field, state.sim.probeNx, state.sim.probeNy);
    const tightHud = inner.w < 430;
    drawPillLabel(
      ctx,
      layout.showSpec
        ? `ω=${probe.omega.toFixed(1)} s⁻¹ · ∇·u=${probe.div.toFixed(2)}`
        : tightHud
        ? `∑|u|²/N²=${field.totalFieldEnergy.toFixed(2)} = ∑E(k)`
        : `Parseval: ∑|u|²/N²=${field.totalFieldEnergy.toFixed(3)} = ∑E(k)=${field.totalSpectralEnergy.toFixed(3)}`,
      inner.x + 8,
      inner.y + inner.h - 15,
      {
        align: "left",
        color: PALETTE.ink,
        border: PALETTE.line,
        maxWidth: Math.max(96, inner.w - 16),
        bounds: { x: inner.x, w: inner.w }
      }
    );

    const statusText =
      model === "mse"
        ? "MSE: High-k blurred"
        : model === "fm_raw"
        ? field.divL2 > 0.04
          ? `Flow Match (${nfe} NFE): leak!`
          : `Flow Match (${nfe} NFE): low leak`
        : model === "pbfm"
        ? `PBFM (${nfe} NFE + Leray)`
        : "DNS K41 -5/3 truth";

    drawPillLabel(
      ctx,
      statusText,
      inner.x + inner.w - 8,
      tightHud ? inner.y + 15 : inner.y + inner.h - 15,
      {
        align: "right",
        color: accent,
        border: `${accent}66`,
        bounds: { x: inner.x + 2, y: inner.y + 2, w: inner.w - 4, h: inner.h - 4 }
      }
    );

    ctx.restore();

    // Promoted Log-Log Kolmogorov Energy Spectrum Panel
    if (layout.showSpec && layout.specBox) {
      const slopeOk = Math.abs(field.spectralSlope - -5 / 3) < 0.28;
      const specInner = drawPanelFrame(
        ctx,
        layout.specBox.x,
        layout.specBox.y,
        layout.specBox.w,
        layout.specBox.h,
        "Log-Log Energy Spectrum E(k)",
        `Slope ${field.spectralSlope.toFixed(2)} (K41 -1.67)`,
        slopeOk ? PALETTE.green : accent
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(specInner.x, specInner.y, specInner.w, specInner.h);
      ctx.clip();

      const padL = 38;
      const padR = 12;
      const padT = 24;
      const padB = specInner.h < 150 ? 38 : 48;
      const pw = Math.max(60, specInner.w - padL - padR);
      const ph = Math.max(36, specInner.h - padT - padB);
      const gx0 = specInner.x + padL;
      const gy0 = specInner.y + padT;

      const logKMin = Math.log10(1);
      const logKMax = Math.log10(14);
      const logEMin = -2.8;
      const logEMax = 0.5;
      const xOfK = (k: number) =>
        gx0 + ((Math.log10(k) - logKMin) / (logKMax - logKMin)) * pw;
      const yOfE = (e: number) => {
        const le = clamp(Math.log10(Math.max(1e-5, e)), logEMin, logEMax);
        return gy0 + ph - ((le - logEMin) / (logEMax - logEMin)) * ph;
      };

      // Grid lines
      ctx.strokeStyle = PALETTE.soft;
      ctx.lineWidth = 1;
      for (const le of [-2, -1, 0]) {
        const y = yOfE(Math.pow(10, le));
        ctx.beginPath();
        ctx.moveTo(gx0, y);
        ctx.lineTo(gx0 + pw, y);
        ctx.stroke();
        ctx.fillStyle = PALETTE.mute;
        ctx.font = "500 9.5px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`10^${le}`, gx0 - 5, y);
      }
      for (const k of [1, 2, 5, 10, 14]) {
        const x = xOfK(k);
        ctx.beginPath();
        ctx.moveTo(x, gy0);
        ctx.lineTo(x, gy0 + ph);
        ctx.stroke();
        ctx.fillStyle = PALETTE.sub;
        ctx.font = "500 9.5px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillText(`k=${k}`, x, gy0 + ph + 4);
      }

      // Axes border
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(gx0, gy0, pw, ph);

      // Shaded collapse gap when MSE blurs high-k energy
      if (model === "mse") {
        ctx.beginPath();
        field.kBins.forEach((k, i) => {
          const px = xOfK(k);
          const py = yOfE(field.kolmogorovRef[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        for (let i = field.kBins.length - 1; i >= 0; i--) {
          ctx.lineTo(xOfK(field.kBins[i]), yOfE(field.energySpectrum[i]));
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(227, 73, 72, 0.14)";
        ctx.fill();
      }

      // Dashed K41 k^(-5/3) reference
      ctx.save();
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      field.kBins.forEach((k, i) => {
        const px = xOfK(k);
        const py = yOfE(field.kolmogorovRef[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();

      // Active model spectrum
      ctx.beginPath();
      field.kBins.forEach((k, i) => {
        const px = xOfK(k);
        const py = yOfE(field.energySpectrum[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.strokeStyle = accent;
      ctx.lineWidth = 2.6;
      ctx.stroke();

      for (let i = 0; i < field.kBins.length; i++) {
        ctx.fillStyle = accent;
        ctx.beginPath();
        ctx.arc(xOfK(field.kBins[i]), yOfE(field.energySpectrum[i]), 2.6, 0, Math.PI * 2);
        ctx.fill();
      }

      const specBounds = {
        x: specInner.x + 2,
        y: specInner.y + 2,
        w: Math.max(40, specInner.w - 4),
        h: Math.max(30, specInner.h - 4)
      };

      // Top summary pills positioned strictly above the plot border (gy0 = specInner.y + 24)
      drawPillLabel(
        ctx,
        `${modelSub} vs K41`,
        specInner.x + 6,
        specInner.y + 11,
        {
          align: "left",
          color: accent,
          border: `${accent}55`,
          font: "600 9.5px ui-monospace, monospace",
          padX: 6,
          padY: 2,
          bounds: specBounds
        }
      );

      drawBadge(
        ctx,
        "Dashed: K41 k^(-5/3)",
        gx0 + pw - 62,
        specInner.y + 11,
        PALETTE.slate,
        { maxWidth: Math.max(70, specInner.w * 0.52), bounds: specBounds }
      );

      // Bottom spectral KPIs inside panel
      drawPillLabel(
        ctx,
        `Slope ${field.spectralSlope.toFixed(2)}`,
        specInner.x + 6,
        specInner.y + specInner.h - 12,
        {
          align: "left",
          color: slopeOk ? PALETTE.green : PALETTE.red,
          border: `${slopeOk ? PALETTE.green : PALETTE.red}55`,
          font: "600 9.5px ui-monospace, monospace",
          padX: 6,
          padY: 2,
          bounds: specBounds
        }
      );
      const divBad = field.divL2 > 0.04;
      drawPillLabel(
        ctx,
        `||∇·u||₂=${field.divL2.toFixed(3)}`,
        specInner.x + specInner.w - 6,
        specInner.y + specInner.h - 12,
        {
          align: "right",
          color: divBad ? PALETTE.red : PALETTE.green,
          border: `${divBad ? PALETTE.red : PALETTE.green}55`,
          font: "600 9.5px ui-monospace, monospace",
          padX: 6,
          padY: 2,
          bounds: specBounds
        }
      );

      ctx.restore();
    }

    const handles = lab13GenerativeTurbulence.getHandles!(safe, state);
    for (const h of handles) {
      drawDragHandle(ctx, h, {
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        accent: h.id === "probe" ? PALETTE.ink : PALETTE.purple,
        labelOffsetY: h.y < inner.y + 34 ? 22 : -22,
        bounds: inner
      });
    }
  },
  Inspector: Lab13Inspector
};
