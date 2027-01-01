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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: PBFM Turbulence",
      body: "Watch storm clouds churn, smoke curl behind a jet wing, or cream swirl into coffee, and you see chaotic spinning eddies spanning every size from wide billows down to tiny wisps. In this lab, you will see why standard deterministic neural networks turn sharp turbulence into gray blur, and how physics-guided generative flows restore crisp eddies without leaking fluid mass.",
      callout: "Compare Kolmogorov -5/3 cascades across DNS, MSE spectral collapse, unconstrained Flow Matching, and divergence-free Physics-Based Flow Matching (PBFM).",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-blur-problem",
      kicker: "Turbulent Cascades",
      title: "Why AI Turbulence Predictors Blur Fine Eddies",
      body: "On screen right now is a **Direct Numerical Simulation (DNS)** reference slice, meaning a clean Navier-Stokes snapshot with every swirl resolved. Colors map local **vorticity** $\\omega = \\partial v / \\partial x - \\partial u / \\partial y$, which measures local spin rate in inverse seconds ($\\text{s}^{-1}$): orange marks clockwise spin, blue marks counterclockwise spin, and thin black arrows trace local velocity vectors. When a standard deterministic network hedges over unpredictable small swirls, it averages sharp vortices into smooth paste (a **neural-model artifact**, not real physics). Any trustworthy generative turbulence surrogate must clear two hurdles at once: keep sharp multiscale eddies alive *and* preserve strict volume conservation without fake mass leaks.",
      callout: "Orange and blue patches map counter-rotating turbulent eddies in DNS truth while thin black arrows trace local velocity vectors.",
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
      body: "Slide 1 showed swirling eddies by eye, yet eyeballing a picture cannot prove whether a surrogate kept tiny swirls intact. To measure every eddy size objectively, look at the **log-log energy spectrum** $E(k)$ on the right.\n\nThe horizontal axis is **wavenumber** $k$: small $k$ on the left counts wide, slow billows, while large $k$ on the right counts tight, tiny swirls. On log-log axes, power laws draw as straight lines. Better yet, **Parseval's identity** guarantees total kinetic energy is identical whether you sum squared velocities across space ($\\sum |\\mathbf{u}|^2 / N^2$) or sum energy across Fourier shells ($\\sum E(k)$).\n\nIn 3D turbulence, **vortex stretching** pulls big eddies into thinner tubes across an **inertial subrange** obeying **Kolmogorov's K41 law**, $E(k) \\propto k^{-5/3}$ (the dashed line of slope `-1.67`). Quick gut check: doubling wavenumber $k$ cuts energy $E(k)$ by $2^{5/3} \\approx 3.2$ times. Real 2D turbulence lacks vortex stretching and conserves **enstrophy**, creating a steeper $k^{-3}$ slope; here our 2D synthetic slice matches the 3D $k^{-5/3}$ benchmark so you can practice diagnosing K41 collapse. Next, we test deterministic MSE training.",
      callout: "Healthy turbulence tracks the dashed K41 line (slope -1.67) cleanly from wide low-k eddies down to fine high-k swirls.",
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
      body: "Slide 2 showed exact DNS turbulence tracking the dashed $k^{-5/3}$ line all the way out to $k = 14$. Now switch to a deterministic neural network trained with **Mean-Squared Error (MSE)** loss, which minimizes average squared pixel error. Why does such a popular loss fail so badly here?\n\nTry a tiny two-outcome thought experiment. Large background currents stay predictable for a few steps, yet tiny high-$k$ eddies drift unpredictably. Suppose Future A puts a clockwise orange eddy ($+1$) at a spot, while an equally likely Future B puts a counterclockwise blue eddy ($-1$) there. What single guess minimizes squared error against both futures? Their exact average: `0`!\n\nMathematically, MSE rewards predicting the **conditional mean** $\\mathbb{E}[u_{t+\\Delta t} \\mid u_t]$, averaging $+\\omega$ and $-\\omega$ straight to zero. On the left, crisp tiny vortices dissolve into smooth gray paste. On the right, the red $E(k)$ curve plunges below the dashed K41 line for $k > 4$, carving out the shaded red **spectral collapse** gap. Next, we stop averaging futures and sample one crisp realization instead.",
      callout: "The shaded red gap plunging below the dashed K41 line at high k exposes MSE spectral collapse where fine eddies average away.",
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
      body: "Slide 3 showed that averaging uncertain futures under MSE wipes out small eddies. Instead of averaging, **Flow Matching (FM)** learns a velocity field $dx / dt = v_\\theta(x, t)$ that carries random **Gaussian noise** smoothly into one sharp, plausible turbulent snapshot in a handful of **NFE** (**Neural Function Evaluations**, the number of ODE solver steps). Look at both panels right now at just `2` NFE: vivid orange and blue eddies snap back into focus, and the amber $E(k)$ curve climbs right onto the dashed K41 line!\n\nYet look closely at the amber **divergence** readout $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ at the bottom right. In real incompressible water or slow air, inflow must equal outflow at every point, so $\\nabla\\cdot\\mathbf{u} = \\partial u / \\partial x + \\partial v / \\partial y = 0$ strictly. Quick gut check: positive divergence acts like a hidden faucet creating fluid out of nowhere; negative divergence acts like a hidden drain. Taking just two unconstrained ODE steps drifts off that zero-divergence surface, leaving a **numerical volume leak** ($\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$) that blows up long rollouts. Next, we seal that leak without losing speed or sharpness.",
      callout: "Unconstrained 2-NFE Flow Matching restores sharp high-k eddies along K41 yet leaks artificial divergence (||∇·u||2 > 0).",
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
      body: "Slide 4 revealed a tough dilemma: MSE blurs fine eddies, while `2`-NFE Flow Matching restores sharp eddies at the cost of a fake volume leak. Can we erase the leak without blurring a single swirl?\n\nA classic theorem called the **Helmholtz-Hodge decomposition** says yes. Any velocity field splits cleanly into two perpendicular pieces: pure swirling incompressible eddies plus a curl-free outward leak $\\nabla p$ (those fake faucets and drains). Removing only the leak uses **Leray projection**, $\\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})$. Here the inverse Laplacian $\\Delta^{-1}$ solves a fast pressure Poisson step and subtracts *only* the divergence error. Quick gut check: if $\\nabla\\cdot\\mathbf{u} = 0$ already, the correction is zero and every swirl stays untouched!\n\n**Physics-Based Flow Matching (PBFM)** pairs PDE residual guidance ($\\lambda$) with Leray projection during generation (while **Conservative Flux Operators (CFO)** enforce exact face-flux conservation on unstructured meshes). Look at the green spectrum and green badge on screen: PBFM nails both K41 $-5/3$ and near-zero $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ at `2` NFE. Next, you take the controls.",
      callout: "Green PBFM delivers both targets at 2 NFE: a full K41 -5/3 turbulent cascade and near-zero divergence leak.",
      manimVideo: {
        src: "manim/lab13_helmholtz_leray_projection_2d.mp4",
        caption: "Leray projection solves a fast Poisson step to subtract only the curl-free divergence leak from raw Flow Matching velocities, preserving every turbulent swirl intact."
      },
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
      body: "Start with our ground-truth **DNS** vorticity box $\\omega(x, y)$ paired with its log-log energy spectrum $E(k)$. Its **Spectral Slope** near `-1.67` confirms a healthy Kolmogorov K41 cascade, while **Parseval's identity** checks real-space mean squared velocity $\\frac{1}{N^2}\\sum|\\mathbf{u}|^2$ against Fourier-shell energy $\\sum E(k)$. Right now large-scale shear forcing starts turned off.\n\nA student argues that adding a wide vortex in physical space boosts local kinetic energy without keeping $\\frac{1}{N^2}\\sum|\\mathbf{u}|^2$ locked to $\\sum E(k)$, or that it lifts tiny high-$k$ swirls just as strongly as wide low-$k$ modes. Test both claims by energizing the DNS flow with substantial large-scale shear forcing and dragging the **Shear Eddy** handle across the domain while watching $E(k)$ and the Parseval energy sum.",
      tryPrompt:
        "Test the student's claims by energizing the DNS flow with substantial large-scale shear forcing and moving the Shear Eddy handle across the field while comparing $E(k)$ and Parseval energy.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.0 },
      visibleControls: ["shearStrength"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["shear"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.52, ny: 0.50 },
      goal: {
        prompt: "Energize the DNS field with clear large-scale shear forcing and verify how energy distributes across $E(k)$ and Parseval's identity.",
        hint: "Which end of the wavenumber axis $k$ receives energy from a wide shear vortex, and why must the unitary DFT keep $\\frac{1}{N^2}\\sum|\\mathbf{u}|^2$ equal to $\\sum E(k)$?",
        check: (_sim, params) => Number(params.shearStrength ?? 0) >= 0.25,
        progressText: (sim, params) => {
          const s = Number(params.shearStrength ?? 0);
          const f = getField(sim, params);
          return `Shear forcing = ${s.toFixed(2)} · Parseval ∑E(k) = ${f.totalSpectralEnergy.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just refuted both claims and verified energy conservation between real space and wavenumber space directly on a turbulent field. Injecting a wide shear vortex lifts low-wavenumber energy on the left of E(k) while raising spatial mean-squared velocity by the exact same amount under Parseval's identity. Evaluating neural turbulence surrogates therefore requires inspecting the full spectrum rather than coarse visual shapes alone, with the honest caveat that matching global E(k) alone still misses local phase coherence and non-Gaussian intermittency.",
      takeaway:
        "Turbulent cascades carry energy from large forcing scales down to tiny swirls while conserving total kinetic energy identically in real space and Fourier shells.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "E(k) = C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}, \\qquad \\frac{1}{N^2}\\sum_{i,j}|\\mathbf{u}_{ij}|^2 = \\sum_{\\mathbf{k}}|\\hat{\\mathbf{u}}(\\mathbf{k})|^2",
        note:
          "3D vortex stretching drives a forward $k^{-5/3}$ cascade, whereas 2D enstrophy conservation yields Kraichnan's dual $k^{-5/3}$ and $k^{-3}$ cascades.",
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
          body: "Step 1 injected a clean eddy into exact DNS turbulence where every wavenumber carried its full K41 energy. Now imagine training a deterministic neural network to jump ten timesteps ahead inside this chaotic box. Wide background currents stay fairly predictable, yet tiny high-$k$ eddies drift randomly out of phase.\n\nSuppose two equally likely futures shift the exact same sharp eddy half a wavelength apart: one puts clockwise spin $+\\omega$ at a spot, while the other puts counterclockwise spin $-\\omega$ there. Minimizing squared pixel error (**MSE**) forces the network to output the **conditional mean** $\\mathbb{E}[u_{t+\\Delta t} \\mid u_t]$, averaging $+\\omega$ and $-\\omega$ straight to zero. That averaging artifact leaves wide $k = 1$ to $3$ flow intact while wiping out fine $k > 4$ energy. Next, you diagnose this collapse directly on the MSE vorticity field and energy spectrum.",
          callout: "MSE averages opposite plausible vortex phases together, preserving large background shapes while erasing small turbulent swirls.",
          presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the deterministic **MSE** model shows a muted, smoothed vorticity map on the left and a red spectrum curve on the right that tracks the dashed K41 line at wide scales ($k = 1$ to $3$) before diving into the shaded red gap for $k > 4$.\n\nA project lead sees low single-step pixel error and accurate low-$k$ currents and claims this MSE surrogate is safe for multi-step aerodynamic drag and mixing rollouts. Drag the **Vorticity Probe** across the smoothed MSE eddies to measure muted local spin $\\omega$, compare the red high-$k$ tail against K41, and identify the exact mathematical mechanism causing that missing fine-scale energy below.",
      tryPrompt:
        "Inspect the muted eddies with the Vorticity Probe and examine the red high-k spectral drop below K41 to pinpoint the statistical flaw in MSE regression.",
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
          "For a chaotic high-$k$ Fourier mode $\\hat{u}(k) = A_k e^{i\\phi_k}$ whose phase $\\phi_k$ becomes uniformly random over $[0, 2\\pi)$ across plausible turbulent futures, what does the Bayes-optimal MSE prediction $\\mathbb{E}[\\hat{u}(k) \\mid u_0]$ converge to, and where does the missing energy go?",
        options: [
          "The conditional mean collapses toward zero amplitude ($\\mathbb{E}[e^{i\\phi_k}] = 0$), and the missing spectral energy equals the conditional variance $\\operatorname{Var}(\\hat{u}(k) \\mid u_0)$ lost to phase averaging",
          "The conditional mean preserves full amplitude $A_k$ because MSE automatically picks the most probable single phase $\\phi_k$",
          "The conditional mean doubles the high-$k$ energy because squaring errors amplifies positive and negative swirls equally",
          "The conditional mean shifts all high-$k$ energy downward into $k = 1$ via Parseval conservation"
        ],
        correctIndex: 0,
        hint: "What is the expected value of $e^{i\\phi_k}$ when $\\phi_k$ is uniform on $[0, 2\\pi)$, and how does $\\mathbb{E}[|\\hat{u}|^2]$ split under the law of total variance?",
        explanation:
          "When phase $\\phi_k$ decorrelates uniformly over $[0, 2\\pi)$, $\\mathbb{E}[e^{i\\phi_k}] = 0$ drives the Bayes-optimal MSE mean $\\mathbb{E}[\\hat{u}(k) \\mid u_0]$ toward zero. By the law of total variance, $\\mathbb{E}[|\\mathbb{E}[\\hat{u}|u_0]|^2] = \\mathbb{E}[|\\hat{u}|^2] - \\operatorname{Var}(\\hat{u} \\mid u_0)$, so all unpredictable phase variance disappears straight out of the high-$k$ energy tail."
      },
      whyExplanation:
        "You just pinpointed the statistical root cause of blurry deterministic fluid surrogates. Whenever future small-eddy phases decorrelate, L2 regression outputs the conditional mean and drains kinetic energy equal to the conditional variance right out of the high-wavenumber tail. In autoregressive rollouts, that damping compounds exponentially and ruins turbulent mixing and wake drag; replacing deterministic regression with a generative sampler lets the model draw one sharp, coherent realization, at the tradeoff of stochastic variance across samples and multi-step sampling cost.",
      takeaway:
        "Deterministic MSE surrogates hedge over uncertain small-eddy phases by outputting their average, erasing fine vortices and collapsing the high-k energy tail.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\hat{u}_{\\text{MSE}} = \\mathbb{E}[u_{t+\\Delta t} \\mid u_t] \\implies E_{\\text{MSE}}(k) \\ll C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}\\;\\;(k > 4)",
        note:
          "Phase uncertainty grows rapidly with wavenumber $k$, causing deterministic conditional-mean regression to attenuate the inertial subrange.",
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
          title: "Sampling Sharp Eddies With Flow Matching (and the Divergence Leak)",
          body: "Step 2 showed why deterministic MSE erases fine swirls. **Flow Matching (FM)** breaks out of that blurry average by treating turbulence forecasting as generative transport. Starting from random Gaussian noise $x_0$, it integrates a learned velocity ODE $dx_t / dt = v_\\theta(x_t, t)$ over a budget of **NFE** (Neural Function Evaluations, or discrete solver steps) to land on one crisp eddy realization.\n\nWhy does an unconstrained flow still stumble at real-time speed? To run in milliseconds, we try taking only `2` coarse ODE steps. Those giant discrete steps overshoot the curved surface of incompressible velocity fields, leaving an artificial **numerical volume leak** measured by root-mean-square divergence $\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$. Next, you test whether refining ODE integration shrinks that discretization leak before Step 4 eliminates it at `2` NFE.",
          callout: "Few-step unconstrained Flow Matching brings sharp eddies back along K41 yet leaves an ODE discretization divergence leak.",
          presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, unconstrained **Flow Matching** runs at `2` NFE: vivid small-scale vortices return and the amber spectrum tracks the $-5/3$ K41 line, yet the bottom-right divergence badge warns that $\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$, violating incompressible mass conservation ($\\nabla\\cdot\\mathbf{u} = 0$).\n\nA colleague sees that leak at `2` NFE and argues that unconstrained Flow Matching cannot shrink divergence error at all even with finer ODE integration, because the network lacks a hard projection layer. Test that claim by exploring the solver step budget while dragging the **Vorticity Probe** across the field, and observe both how $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ responds and what happens to neural compute cost.",
      tryPrompt:
        "Test the colleague's claim on unconstrained Flow Matching by finding an ODE step regime that clearly reduces the RMS divergence leak, while noting the latency cost.",
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleControls: ["nfe", "model"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the fixed-leak claim by refining unconstrained Flow Matching's ODE integration until RMS divergence clearly drops.",
        hint: "When integrating $dx_t/dt = v_\\theta(x_t, t)$ from $t = 0$ to $1$ with step size $\\Delta t = 1 / \\text{NFE}$, how does shrinking $\\Delta t$ alter discrete truncation drift off the $\\nabla\\cdot\\mathbf{u} = 0$ manifold?",
        check: (_sim, params) => Number(params.nfe ?? 2) >= 5,
        progressText: (sim, params) => {
          const nfe = clamp(Math.round(Number(params.nfe ?? 2)), 1, 8);
          const f = getField(sim, params);
          return `Flow steps NFE = ${nfe} · ||∇·u||₂ = ${f.divL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just refuted the fixed-leak claim and exposed the accuracy-versus-latency tradeoff of unconstrained generative PDE samplers. Shrinking step size dt = 1/NFE cuts O(dt^p) ODE truncation drift off the divergence-free manifold while keeping the K41 spectrum sharp. Yet the systems tradeoff is steep: each additional NFE multiplies neural inference latency linearly, and even fine unconstrained stepping never guarantees exact machine-zero divergence without an explicit physics projection.",
      takeaway:
        "Unconstrained generative Flow Matching recovers crisp turbulent cascades over MSE, yet low-NFE stepping leaks artificial divergence unless refined or projected.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\frac{dx_t}{dt} = v_\\theta(x_t, t \\mid u_0), \\qquad \\|\\nabla\\cdot\\hat{\\mathbf{u}}_{\\text{raw}}\\|_2 > 0\\;\\;(\\text{low NFE})",
        note:
          "**GenCFD** samples sharp turbulent statistics via probability-flow transport, but discrete few-step ODE integration leaks compressible divergence error without projection.",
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
          body: "Step 3 reduced divergence leaks only by spending extra neural evaluations per timestep. Can we get exact volume conservation while keeping our fast `2`-NFE budget? The **Helmholtz-Hodge decomposition** proves every vector field splits perpendicularly into two parts: pure swirling incompressible eddies plus a curl-free pressure-gradient leak $\\nabla p$ that holds 100 percent of the divergence error.\n\n**Leray projection** $\\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})$ solves a fast Poisson equation (written with inverse Laplacian $\\Delta^{-1}$) on $\\nabla\\cdot\\mathbf{u}$ and subtracts *only* that fake gradient leak. Every swirling eddy stays completely sharp. **Physics-Based Flow Matching (PBFM)** combines PDE residual guidance (weight $\\lambda$) with Leray projection during generation, while **Conservative Flux Operators (CFO)** bake exact face-flux conservation straight into unstructured meshes. Next, you test whether enforcing conservation at `2` NFE blurs fine eddies.",
          callout: "Leray projection removes only the curl-free divergence leak via a fast Poisson solve without blurring rotational eddies.",
          presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "The previous bridge showed how Helmholtz-Hodge projection separates curl-free divergence leaks from rotational swirls. Right now **PBFM** starts at a lean `2`-NFE budget with physics guidance disabled ($\\lambda = 0$), showing the same red divergence-leak warning as unconstrained Flow Matching.\n\nA skeptical engineer argues that forcing $\\nabla\\cdot\\mathbf{u} = 0$ at just `2` NFE must act like a spatial smoothing filter, eliminating divergence only by blurring fine eddies and pulling the green spectrum down below K41 like MSE. Test and falsify that claim at the lean `2`-NFE budget by reaching near-zero divergence ($\\|\\nabla\\cdot\\mathbf{u}\\|_2 < 0.01$) while verifying whether the green $E(k)$ curve remains locked on $-5/3$.",
      tryPrompt:
        "Falsify the blur-tradeoff claim at `2` NFE by achieving near-zero divergence ($\\|\\nabla\\cdot\\mathbf{u}\\|_2 < 0.01$) while checking whether high-k eddies stay sharp along K41.",
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleControls: ["lambdaPhys", "nfe"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the blur-tradeoff claim by driving RMS divergence below `0.01` at a lean step budget while preserving the K41 spectrum.",
        hint: "In the orthogonal Helmholtz-Hodge split, does subtracting the curl-free gradient $\\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})$ affect rotational vorticity $\\omega = \\nabla\\times\\mathbf{u}$, and which coupling weight activates physics-guided projection?",
        check: (sim, params) =>
          Number(params.lambdaPhys ?? 0) >= 1.0 && getField(sim, params).divL2 < 0.01,
        progressText: (sim, params) => {
          const lam = Number(params.lambdaPhys ?? 0);
          const f = getField(sim, params);
          return `Guidance λ = ${lam.toFixed(1)} · ||∇·u||₂ = ${f.divL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just refuted the blur-tradeoff claim and resolved the speed-versus-conservation dilemma of generative turbulence. Because curl(grad p) = 0 identically, orthogonal Leray projection paired with PDE residual guidance (lambda) strips out only the curl-free compressible leak while leaving rotational vorticity omega untouched, achieving both ||div u||_2 < 0.01 and a full K41 -5/3 cascade in 2 NFE. The practical engineering tradeoff is the Poisson solve cost: trivial via O(N log N) FFT on periodic boxes, yet requiring fast multigrid solvers or face-conservative architectures like CFO on complex irregular 3D CAD meshes.",
      takeaway:
        "PBFM combines PDE residual guidance with orthogonal Leray projection to enforce ∇·u = 0 and preserve sharp K41 cascades in just 2 NFE.",
      formalization: {
        label: "Formalize the Math",
        formula:
          "\\mathcal{L}_{\\text{PBFM}} = \\mathbb{E}\\big[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|^2 + \\lambda\\,\\|\\mathcal{R}(\\hat{x}_1)\\|^2\\big], \\quad \\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})",
        note:
          "**PBFM** enforces divergence-free manifolds in `2` to `4` NFE via residual guidance and Leray projection, complementing **Conservative Flux Operators (CFO)** on unstructured meshes.",
        citations: ["pbfm2026", "cfo2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab13-q1-k41-slope",
      title: "Quantitative Scaling: 3D K41 (-5/3) vs 2D Enstrophy (-3)",
      question:
        "Across an inertial subrange, 3D turbulence scales as $E(k) \\propto k^{-5/3}$ while a strictly 2D forward enstrophy cascade scales as $E(k) \\propto k^{-3}$. When wavenumber $k$ increases by a factor of `8` (from $k = 1$ to $k = 8$), how do their energy drops compare?",
      options: [
        "Both drop by `8x` because power-law slopes only affect low-wavenumber forcing scales",
        "3D K41 drops by $8^{5/3} = 32\\times$, whereas 2D enstrophy drops by $8^3 = 512\\times$ (`16x` steeper) because 2D lacks vortex stretching ($\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u} \\equiv 0$)",
        "2D drops more gently than 3D because enstrophy conservation injects extra energy into high-$k$ eddies",
        "3D K41 rises by $32\\times$ at $k = 8$ because vortex stretching creates net kinetic energy"
      ],
      correctIndex: 1,
      hint: "Compute $8^{-5/3} = (2^3)^{-5/3} = 2^{-5}$ versus $8^{-3} = 2^{-9}$: why does 2D drop faster at high $k$?",
      explanation:
        "Evaluating $8^{-5/3} = 2^{-5} = 1/32$ versus $8^{-3} = 1/512$ shows the 2D forward enstrophy spectrum falls `16x` faster across one octave of `8x` in wavenumber. Physically, 3D vortex stretching $\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u}$ carries energy forward down to fine scales, whereas in 2D it vanishes identically and enstrophy conservation steepens the downscale slope to $k^{-3}$."
      ,
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q2-parseval",
      title: "Diagnosing Spectrum Bugs With Parseval's Identity",
      question:
        "An engineer computes a 2D discrete Fourier energy spectrum $E(k)$ of a DNS velocity field $\\mathbf{u}$ and discovers that $\\sum E(k)$ is `4x` larger than spatial mean-squared velocity $\\frac{1}{N^2}\\sum|\\mathbf{u}|^2$. A teammate blames turbulent viscosity for the mismatch. What does Parseval's theorem actually prove?",
      options: [
        "High viscosity breaks Parseval's identity whenever small eddies dissipate into heat",
        "A `4x` mismatch is expected whenever the flow satisfies Kolmogorov's $k^{-5/3}$ law",
        "There is a pure FFT normalization or shell-binning bug in the analysis code, because Parseval guarantees $\\frac{1}{N^2}\\sum|\\mathbf{u}|^2 = \\sum E(k)$ identically for every velocity field regardless of viscosity",
        "Parseval's theorem holds only when divergence $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ equals zero"
      ],
      correctIndex: 2,
      hint: "Does the unitary discrete Fourier transform depend on the fluid's Navier-Stokes viscosity, or is $\\frac{1}{N^2}\\sum|\\mathbf{u}|^2 = \\sum E(k)$ an exact algebraic identity for any grid field?",
      explanation:
        "Parseval's theorem is an exact inner-product identity of the discrete Fourier transform that holds for any discrete vector field (viscous, inviscid, turbulent, or even compressible). A `4x` discrepancy immediately exposes an implementation bug such as missing a $1/N^2$ factor or double-counting conjugate Hermitian modes."
      ,
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q3-mse-diagnostic",
      title: "Why Lower Single-Step RMSE Still Fails Multi-Step Rollouts",
      question:
        "A deterministic MSE turbulence surrogate achieves lower single-step pixel RMSE than a Flow Matching sample on chaotic eddies, so a manager concludes MSE will also predict better `50`-step rollout drag and mixing. What is the flaw in that conclusion?",
      options: [
        "Flow Matching always has lower single-step RMSE than MSE on chaotic flows by Jensen's inequality",
        "MSE loss automatically over-energizes wavenumbers $k > 10$ until the rollout explodes",
        "Single-step pixel RMSE measures divergence error $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ directly",
        "Single-step RMSE rewards conditional-mean averaging that cancels uncertain high-$k$ eddy phases; over $n$ rollout steps that high-$k$ damping compounds as $\\alpha(k)^n \\to 0$, destroying fine vortices and triad mixing"
      ],
      correctIndex: 3,
      hint: "If a surrogate predicts $\\mathbb{E}[u_{t+\\Delta t} \\mid u_t]$ and attenuates high-$k$ energy by a factor $\\alpha(k) < 1$ on every step, what happens after $n = 50$ autoregressive steps?",
      explanation:
        "By definition, the conditional mean minimizes expected single-step L2 error even though it is an unphysical blurred average with depleted high-$k$ variance. Feeding that blurred state back autoregressively compounds high-$k$ attenuation as $\\alpha(k)^n \\to 0$, collapsing turbulent mixing and corrupting large-scale nonlinear triad feedback."
      ,
      presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q4-nfe-vs-leray",
      title: "Why Spectral Leray Projection Does Not Blur Vorticity",
      question:
        "A teammate warns that applying Fourier Leray projection $\\widehat{\\mathbb{P}\\mathbf{u}}(\\mathbf{k}) = (\\mathbf{I} - \\mathbf{k}\\mathbf{k}^\\top/|\\mathbf{k}|^2)\\hat{\\mathbf{u}}(\\mathbf{k})$ to a `2`-NFE PBFM sample will damp sharp small-scale vorticity $\\omega = \\nabla\\times\\mathbf{u}$ just like Gaussian blurring. Why is that mathematically false?",
      options: [
        "Because $\\mathbf{k} \\times (\\mathbf{k}\\hat{p}) \\equiv \\mathbf{0}$, Leray projection subtracts strictly the longitudinal curl-free leak while leaving the transverse rotational component and vorticity $\\omega$ identically unchanged",
        "Because Leray projection only modifies modes with $k \\le 2$ and skips all high-$k$ eddies",
        "Because Leray projection replaces the velocity field with its deterministic MSE conditional mean",
        "Because subtracting $\\nabla p$ amplifies vorticity $\\omega$ by a factor of $|\\mathbf{k}|^2$ at every wavenumber"
      ],
      correctIndex: 0,
      hint: "Take the curl of the subtracted pressure-gradient term $\\nabla p$ (or cross product $i\\mathbf{k} \\times (i\\mathbf{k}\\hat{p})$ in Fourier space): what does $\\nabla \\times (\\nabla p)$ equal?",
      explanation:
        "By the Helmholtz-Hodge theorem, the longitudinal vector $\\mathbf{k}\\hat{p}$ is strictly orthogonal to every solenoidal mode ($\\mathbf{k}\\cdot\\hat{\\mathbf{u}}_{\\perp} = 0$) and has identically zero curl ($\\nabla\\times\\nabla p \\equiv 0$). Leray projection therefore erases 100 percent of divergence error with zero viscous blurring of eddies."
      ,
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 1.4, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [1, 2]
    },
    {
      id: "lab13-q5-divergence-risk",
      title: "Why Unprojected 2-NFE Flow Matching Destabilizes Rollouts",
      question:
        "An unconstrained `2`-NFE Flow Matching generator produces a crisp snapshot whose initial $E(k)$ curve matches Kolmogorov $k^{-5/3}$ accurately, yet its multi-step incompressible rollout blows up within `15` steps. What hidden failure caused the blowup?",
      options: [
        "Matching $E(k) \\propto k^{-5/3}$ automatically triggers MSE spectral collapse on step `2`",
        "Coarse `2`-step ODE drift leaves non-zero divergence ($\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$), acting as phantom fluid sources and sinks that corrupt the elliptic pressure field and compound across rollout steps",
        "Two-step Flow Matching violates Parseval's identity on every periodic grid",
        "Unconstrained Flow Matching enforces zero vorticity $\\omega = 0$ across the inertial subrange"
      ],
      correctIndex: 1,
      hint: "In incompressible Navier-Stokes, what physical conservation law does a non-zero $\\nabla\\cdot\\mathbf{u}$ violate inside every grid cell, and what happens when that error feeds back into pressure?",
      explanation:
        "A healthy initial $E(k)$ spectrum checks kinetic energy per shell, not local mass conservation. Non-zero $\\nabla\\cdot\\mathbf{u}$ creates phantom mass sources and sinks inside grid cells that inject spurious pressure gradients and destabilize autoregressive incompressible rollouts unless corrected by PDE guidance and Leray projection (PBFM) or conservative face fluxes (CFO)."
      ,
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-blur-problem",
      slideIds: ["intro-0-overview", "intro-1-blur-problem"],
      title: "Vorticity-Streamfunction Formulation and DNS Resolution Cost",
      category: "theory",
      formula:
        "\\omega = \\nabla \\times \\mathbf{u} = \\frac{\\partial v}{\\partial x} - \\frac{\\partial u}{\\partial y}, \\qquad N_{\\text{DNS,3D}} \\sim \\mathrm{Re}^{9/4}",
      markdown:
        "Vorticity $\\omega$ measures twice the local angular rotation rate of fluid parcels, isolating coherent spinning eddies cleanly from uniform translation [@pope2000]. Resolving every eddy from the largest integral scale $L$ down to the Kolmogorov viscous cutoff $\\eta = (\\nu^3/\\varepsilon)^{1/4}$ scales 3D **Direct Numerical Simulation (DNS)** grid points as $(L/\\eta)^3 \\sim \\mathrm{Re}^{9/4}$ and total space-time floating-point cost as $\\mathrm{Re}^3$ once CFL time stepping is included [@pope2000]. That explosive cost motivates learned generative surrogates that sample unresolved fine scales cheaply [@thuerey2021pbdl].",
      citations: ["pope2000", "thuerey2021pbdl"]
    },
    {
      id: "dd-intro-2-k41-spectrum",
      slideId: "intro-2-k41-spectrum",
      title: "3D Kolmogorov K41 (-5/3), 2D Kraichnan (-3), and Intermittency",
      category: "theory",
      formula:
        "E_{\\text{3D}}(k) = C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}, \\qquad E_{\\text{2D}}(k) \\sim \\begin{cases} k^{-5/3} & \\text{(inverse energy)} \\\\ k^{-3} & \\text{(forward enstrophy)} \\end{cases}",
      markdown:
        "By dimensional analysis on energy dissipation rate $\\varepsilon$ ($\\text{m}^2/\\text{s}^3$) and wavenumber $k$ ($\\text{m}^{-1}$), Kolmogorov's 1941 theory predicts the universal 3D inertial subrange $E(k) = C_K \\varepsilon^{2/3} k^{-5/3}$ driven by vortex stretching $\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u}$ [@pope2000]. In strictly 2D Navier-Stokes, $\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u} \\equiv 0$ conserves enstrophy $Z = \\frac{1}{2}\\int \\omega^2\\,dA$, producing Kraichnan's dual cascade ($k^{-5/3}$ upscale energy, $k^{-3}$ downscale enstrophy). Beyond second-order spectra, rare violent dissipation bursts (**intermittency**) cause higher-order structure functions to deviate subtly from K41 scaling [@pope2000].",
      citations: ["pope2000"]
    },
    {
      id: "dd-intro-3-mse-collapse",
      slideId: "intro-3-mse-collapse",
      title: "Bayes-Optimal Conditional Expectation and Spectral Variance Loss",
      category: "theory",
      formula:
        "\\hat{u}^*_{\\text{MSE}}(x) = \\arg\\min_f \\mathbb{E}\\!\\left[\\|u - f(u_0)\\|_2^2\\right] = \\mathbb{E}[u \\mid u_0], \\qquad \\mathbb{E}[|\\hat{u}|^2] = \\mathbb{E}[|u|^2] - \\operatorname{Var}(u \\mid u_0)",
      markdown:
        "For any random Fourier mode $\\hat{u}(k) = A_k e^{i\\phi_k}$ with uncertain phase $\\phi_k$, the conditional mean $\\mathbb{E}[\\hat{u}(k) \\mid u_0]$ shrinks in amplitude by the phase coherence factor $|\\mathbb{E}[e^{i\\phi_k}]| \\le 1$ [@thuerey2021pbdl]. By the law of total variance, the spectral energy erased by MSE equals exactly the conditional variance $\\operatorname{Var}(\\hat{u}(k) \\mid u_0)$. Because chaotic phase decorrelation accelerates with wavenumber $k$, deterministic L2 regression acts as a mathematically unavoidable low-pass filter on turbulence regardless of network capacity [@kohl2023acdm; @gencfd2024].",
      citations: ["thuerey2021pbdl", "kohl2023acdm", "gencfd2024"]
    },
    {
      id: "dd-intro-4-fm-div",
      slideId: "intro-4-fm-div",
      title: "Conditional Flow Matching Transport and Few-Step ODE Drift",
      category: "architecture",
      formula:
        "x_t = (1 - t)x_0 + t x_1, \\qquad \\mathcal{L}_{\\text{CFM}}(\\theta) = \\mathbb{E}_{t,x_0,x_1}\\!\\left[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|_2^2\\right]",
      markdown:
        "**Flow Matching** trains a neural velocity field $v_\\theta(x_t, t)$ along straight conditional optimal-transport paths from Gaussian noise $x_0 \\sim \\mathcal{N}(0, I)$ to sharp data snapshots $x_1$ [@lipman2023]. Unlike curved stochastic diffusion SDEs [@ho2020; @song2021], straighter probability-flow ODE paths need far fewer evaluations. Yet even when every training target $x_1$ satisfies $\\nabla\\cdot x_1 = 0$, marginal expectations over crossing transport paths curve in high dimensions, so coarse Euler/Heun steps of size $\\Delta t = 1/\\text{NFE}$ accumulate $O(\\Delta t^p)$ drift off the solenoidal subspace [@gencfd2024; @pbfm2026].",
      citations: ["lipman2023", "ho2020", "song2021", "gencfd2024", "pbfm2026"]
    },
    {
      id: "dd-intro-5-pbfm",
      slideId: "intro-5-pbfm",
      title: "Physics-Based Flow Matching (PBFM) and Conservative Flux Operators",
      category: "architecture",
      formula:
        "\\mathcal{L}_{\\text{PBFM}} = \\mathbb{E}\\!\\left[\\|v_\\theta(x_t, t) - (x_1 - x_0)\\|^2 + \\lambda\\,\\|\\mathcal{R}(\\hat{x}_1)\\|^2\\right], \\qquad \\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})",
      markdown:
        "Naively adding a PDE residual penalty $\\|\\mathcal{R}(\\hat{x}_1)\\|^2$ to flow matching triggers severe gradient conflict at small $t$ because one-step clean estimates $\\hat{x}_1 = x_t + (1 - t)v_\\theta$ are noisy and deviate from physical solutions. **PBFM** resolves this conflict via temporal unrolling and orthogonalized residual alignment paired with **Leray projection** [@pbfm2026]. On irregular engineering meshes where FFT Poisson solves do not apply, **Conservative Flux Operators (CFO)** predict antisymmetric face fluxes so discrete mass and momentum telescope to machine precision [@cfo2025].",
      citations: ["pbfm2026", "cfo2025"]
    },
    {
      id: "dd-step-1-kolmogorov-cascade",
      slideId: "kolmogorov-cascade",
      title: "Parseval Energy Identity and Dealiasing on Periodic 2D Grids",
      category: "theory",
      formula:
        "\\frac{1}{N^2}\\sum_{i=0}^{N-1}\\sum_{j=0}^{N-1} |\\mathbf{u}_{i,j}|^2 = \\sum_{k_x, k_y} |\\hat{\\mathbf{u}}(k_x, k_y)|^2 = \\sum_{k} E(k)",
      markdown:
        "On an $N \\times N$ periodic box, the discrete Fourier transform is unitary up to the $1/N^2$ scaling factor. Summing spectral energy $|\\hat{\\mathbf{u}}(\\mathbf{k})|^2$ inside concentric radial shells $k - \\frac{1}{2} \\le |\\mathbf{k}| < k + \\frac{1}{2}$ produces the isotropic 1D shell spectrum $E(k)$ [@pope2000]. Checking $\\sum E(k) = \\frac{1}{N^2}\\sum|\\mathbf{u}|^2$ to machine precision immediately catches FFT scaling or conjugate-symmetry bugs; in pseudo-spectral DNS, quadratic advection $\\mathbf{u}\\cdot\\nabla\\mathbf{u}$ also requires Orszag's `2/3`-rule dealiasing to prevent high-$k$ energy from folding back onto resolved modes [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-bridge-dns-to-mse",
      slideId: "bridge-dns-to-mse",
      title: "Eddy Turnover Timescale and Multiscale Predictability Limits",
      category: "theory",
      formula:
        "\\tau(k) \\sim \\varepsilon^{-1/3} k^{-2/3}, \\qquad \\tau(k_{\\text{small}}) \\ll \\tau(k_{\\text{large}})",
      markdown:
        "In Kolmogorov turbulence, the **eddy turnover time** $\\tau(k) \\sim \\varepsilon^{-1/3} k^{-2/3}$ shrinks rapidly with wavenumber $k$ [@pope2000]. Large eddies ($k = 1$) stay coherent over many timesteps, while tiny eddies ($k = 10$) overturn and randomize their phases several times over the same horizon (Lorenz's finite predictability barrier). This multiscale predictability gap proves why deterministic autoregressive rollouts can preserve low-$k$ structure while inevitably losing high-$k$ phase information [@kohl2023acdm].",
      citations: ["pope2000", "kohl2023acdm"]
    },
    {
      id: "dd-step-2-mse-spectral-collapse",
      slideId: "mse-spectral-collapse",
      title: "Autoregressive Rollout Instability From High-k Energy Drain",
      category: "systems",
      formula:
        "E_{t+n\\Delta t}(k) \\approx \\alpha(k)^n E_t(k) \\xrightarrow{n\\to\\infty} 0 \\quad (\\alpha(k) < 1)",
      markdown:
        "When an MSE-trained neural operator damps high-$k$ energy by even a mild factor $\\alpha(k) < 1$ per step, unrolling the model autoregressively compounds the decay exponentially as $\\alpha(k)^n$ [@kohl2023acdm]. Worse, draining small-scale vorticity alters nonlinear triad transfers $\\mathbf{u}\\cdot\\nabla\\mathbf{u}$ that feed back into large scales, causing mean-flow drift or distribution-shift blowup. Conditional diffusion and flow-matching models break this decay by sampling from $p(u_{t+\\Delta t} \\mid u_t)$ instead of predicting its mean [@gencfd2024; @thuerey2021pbdl].",
      citations: ["kohl2023acdm", "gencfd2024", "thuerey2021pbdl"]
    },
    {
      id: "dd-bridge-mse-to-fm",
      slideId: "bridge-mse-to-fm",
      title: "Score-Based GenCFD vs Optimal-Transport Flow Matching",
      category: "architecture",
      formula:
        "d\\mathbf{x} = \\left[\\mathbf{f}(\\mathbf{x}, t) - \\frac{1}{2}g(t)^2\\nabla_{\\mathbf{x}}\\log p_t(\\mathbf{x} \\mid u_0)\\right]dt",
      markdown:
        "**GenCFD** showed that conditional score-based diffusion models accurately reproduce 3D turbulent energy spectra, skewness, and spatial correlations where deterministic surrogates collapse [@gencfd2024; @song2021]. Switching from curved variance-preserving diffusion paths to straighter conditional **Flow Matching** trajectories reduces required solver steps from `20` to `50` NFE down to `2` to `8` NFE, cutting inference latency by an order of magnitude while retaining full distributional fidelity [@lipman2023; @pbfm2026].",
      citations: ["gencfd2024", "song2021", "lipman2023", "pbfm2026"]
    },
    {
      id: "dd-step-3-fm-divergence",
      slideId: "fm-divergence",
      title: "Why Unconstrained Neural Velocity Fields Leak Under Finite Steps",
      category: "theory",
      formula:
        "\\nabla\\cdot\\mathbf{u}_{n+1} = \\nabla\\cdot\\mathbf{u}_n + \\Delta t\\,\\nabla\\cdot v_\\theta(\\mathbf{u}_n, t_n) \\neq 0",
      markdown:
        "Although the divergence-free subspace $\\{\\mathbf{u} : \\nabla\\cdot\\mathbf{u} = 0\\}$ is linear, Gaussian noise $x_0$ is NOT divergence-free, so the learned transport velocity $v_\\theta(x_t, t)$ must actively cancel initial noise divergence along $t \\in [0, 1]$ [@pbfm2026]. Small approximation errors in $\\nabla\\cdot v_\\theta$ combine with $O(\\Delta t^p)$ discrete ODE truncation error ($\\Delta t = 1/\\text{NFE}$). Raising NFE shrinks integration error along curved flows yet never guarantees exact $\\|\\nabla\\cdot\\mathbf{u}\\|_2 = 0$ without projection [@chorin1968; @pbfm2026].",
      citations: ["pbfm2026", "chorin1968"]
    },
    {
      id: "dd-bridge-fm-to-pbfm",
      slideId: "bridge-fm-to-pbfm",
      title: "Chorin's Projection, Spectral Inversion, and No-Slip Boundary Splitting",
      category: "theory",
      formula:
        "\\Delta p = \\nabla\\cdot\\mathbf{u}^*, \\qquad \\widehat{\\mathbb{P}\\mathbf{u}}(\\mathbf{k}) = \\left(\\mathbf{I} - \\frac{\\mathbf{k}\\mathbf{k}^\\top}{|\\mathbf{k}|^2}\\right)\\hat{\\mathbf{u}}(\\mathbf{k})",
      markdown:
        "Chorin's projection method enforces incompressibility by solving the pressure Poisson equation $\\Delta p = \\nabla\\cdot\\mathbf{u}^*$ and subtracting $\\nabla p$ [@chorin1968]. On a periodic domain, the Fourier Leray projector $\\mathbf{I} - \\mathbf{k}\\mathbf{k}^\\top/|\\mathbf{k}|^2$ runs in $O(N\\log N)$ and preserves vorticity $\\omega = \\nabla\\times\\mathbf{u}$ identically because $\\mathbf{k}\\times(\\mathbf{k}\\hat{p}) \\equiv \\mathbf{0}$. Near solid no-slip walls, however, operator splitting introduces a subtle $O(\\Delta t)$ numerical boundary-layer pressure error unless rotational incremental pressure-correction formulations are used [@chorin1968; @ferziger2020].",
      citations: ["chorin1968", "ferziger2020"]
    },
    {
      id: "dd-step-4-pbfm-cfo",
      slideId: "pbfm-cfo",
      title: "Coupling Training-Time PDE Guidance With Inference-Time Projection",
      category: "systems",
      formula:
        "\\hat{x}_1(x_t, t) = x_t + (1 - t)\\,v_\\theta(x_t, t), \\qquad \\mathbf{u}_{\\text{final}} = \\mathbb{P}\\!\\left(\\hat{x}_1\\right)",
      markdown:
        "Applying Leray projection solely as a post-hoc patch to an unconstrained raw sample can distort learned pressure-velocity and wall-shear correlations whenever the raw divergence error is large. **PBFM** aligns the learned vector field itself with the PDE residual $\\mathcal{R}(\\hat{x}_1)$ during training (weighted by $\\lambda$), guiding `2`-NFE ODE trajectories right beside the physical manifold so final projection applies only a tiny, clean orthogonal correction [@pbfm2026]. On unstructured industrial meshes, pairing this with face-flux **CFO** delivers fast, stable, strictly conservative generative CFD [@cfo2025].",
      citations: ["pbfm2026", "cfo2025"]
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
