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
      body: "Watch storm clouds churn, smoke curl behind a jet wing, or cream swirl into coffee, and you see chaotic spinning eddies spanning every size from wide billows down to tiny wisps. When engineers train a standard deterministic neural network to forecast chaotic turbulence, the model hedges its bets because small swirls drift unpredictably, averaging sharp vortices into useless gray blur. That blur is a **neural-model artifact**, not real fluid physics.\n\nOn screen right now is a **Direct Numerical Simulation (DNS)** reference slice, meaning a clean Navier-Stokes fluid snapshot with all scales resolved. Colors map local fluid **vorticity** $\\omega = \\partial v / \\partial x - \\partial u / \\partial y$, which measures local spin rate in inverse seconds ($\\text{s}^{-1}$): orange marks clockwise spin, blue marks counterclockwise spin, and thin black arrows trace the local velocity vector field. Any trustworthy generative turbulence surrogate must clear two hurdles at once: keep sharp multiscale eddies alive *and* preserve strict volume conservation without artificial mass leaks.",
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
      body: "Slide 1 showed swirling eddies by eye, yet visual inspection cannot prove whether a surrogate preserves tiny swirls accurately. Look at the **log-log energy spectrum** $E(k)$ on the right. The horizontal axis is **wavenumber** $k$: small $k$ on the left marks wide eddies, and large $k$ on the right marks tiny swirls. On log-log axes, power laws draw as straight lines, and **Parseval's identity** guarantees spatial kinetic energy ($\\sum |\\mathbf{u}|^2 / N^2$) equals total energy summed across Fourier shells ($\\sum E(k)$).\n\nIn 3D turbulence, **vortex stretching** pulls big eddies into smaller tubes across an **inertial subrange** obeying **Kolmogorov's K41 law**, $E(k) \\propto k^{-5/3}$ (the dashed line of slope `-1.67`). Real 2D turbulence lacks vortex stretching and conserves **enstrophy**, creating a steeper $k^{-3}$ slope; here our 2D synthetic slice is tuned to the 3D $k^{-5/3}$ benchmark so you can practice diagnosing K41 collapse. Next, we test deterministic MSE training.",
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
      body: "Slide 2 showed exact DNS turbulence tracking the dashed $k^{-5/3}$ line all the way out to $k = 14$. Now look at what happens when we switch to a deterministic neural network trained with **Mean-Squared Error (MSE)** loss, which minimizes the average squared pixel error between prediction and truth. Why does such a simple, popular loss fail so dramatically on turbulence?\n\nIn chaotic flow, large background currents remain predictable for a while, yet tiny high-$k$ eddies drift randomly out of phase. Suppose one plausible future puts a clockwise orange eddy ($+\\omega$) at a spot while an equally plausible future puts a counterclockwise blue eddy ($-\\omega$) there. Because MSE mathematically rewards predicting the **conditional mean** $\\mathbb{E}[u_{t+\\Delta t} \\mid u_t]$, the network averages $+\\omega$ and $-\\omega$ straight to zero! On the left, crisp tiny vortices dissolve into smooth gray paste; on the right, the red $E(k)$ curve plunges below the dashed K41 line for $k > 4$, carving out the shaded red **spectral collapse** gap. Next, we replace deterministic averaging with generative sampling.",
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
      body: "Slide 3 showed that averaging uncertain futures under MSE kills small eddies. **Flow Matching (FM)** avoids averaging altogether by learning a generative velocity field $dx / dt = v_\\theta(x, t)$ that transports random **Gaussian noise** smoothly into one sharp, plausible turbulent snapshot in just a handful of **NFE** (**Neural Function Evaluations**, the number of ODE solver steps). Look at both panels right now at just `2` NFE: vivid orange and blue eddies snap back into focus, and the amber $E(k)$ curve climbs right back onto the dashed K41 line!\n\nYet look closely at the amber divergence readout $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ at the bottom right. In real incompressible water or slow air, inflow always equals outflow at every point, so **divergence** $\\nabla\\cdot\\mathbf{u} = \\partial u / \\partial x + \\partial v / \\partial y = 0$ strictly. Taking only two unconstrained ODE steps introduces discretization drift off the divergence-free manifold, leaving a **numerical volume leak** ($\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$) that secretly creates and destroys fluid mass and blows up multi-step rollouts. Next, we fix that leak without losing speed or sharpness.",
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
      body: "Slide 4 revealed a tough dilemma: MSE blurs fine eddies, while `2`-NFE Flow Matching restores sharp eddies at the cost of a divergence leak. How can we get both sharpness and mass conservation in two steps? The **Helmholtz-Hodge decomposition** proves any velocity field splits orthogonally into pure divergence-free swirls plus a curl-free outward leak $\\nabla p$.\n\n**Physics-Based Flow Matching (PBFM)** pairs PDE residual guidance ($\\lambda$) with **Leray projection** $\\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})$. Here the inverse Laplacian $\\Delta^{-1}$ solves a fast pressure Poisson step to erase *only* the fake divergence leak without blurring eddies (while **Conservative Flux Operators (CFO)** enforce exact face-flux conservation on unstructured meshes). Look at the green spectrum and green pill on screen: PBFM nails K41 $-5/3$ and near-zero $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ at `2` NFE. Next, you take the controls.",
      callout: "Green PBFM delivers both targets at 2 NFE: a full K41 -5/3 turbulent cascade and near-zero divergence leak.",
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
      body: "Start with our ground-truth **DNS** vorticity box $\\omega(x, y)$ paired with its log-log energy spectrum $E(k)$. Look at the **Spectral Slope** readout fitted across wavenumbers $k = 2$ to $12$: a value near `-1.67` confirms a healthy Kolmogorov K41 cascade, whereas a steeper drop toward `-2.8` warns that fine eddies have been blurred away. Notice also how the **Parseval** check compares mean squared velocity in physical space against total spectral energy across Fourier shells.\n\nIn real turbulent flows, energy enters at large scales (low $k$) from wind shear or moving wings and cascades down to tiny swirls. Right now large-scale shear forcing starts turned off. Energize the box by injecting a substantial large-scale shear eddy, and drag the **Shear Eddy** handle around the field to see how low-$k$ spectral energy rises while physical-space energy and Fourier-shell energy stay locked together by Parseval's identity.",
      tryPrompt:
        "Inject a noticeable large-scale shear eddy into the DNS flow and drag the Shear Eddy handle around the domain while watching E(k) and Parseval energy update together.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.0 },
      visibleControls: ["shearStrength"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["shear"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.10, nx: 0.52, ny: 0.50 },
      goal: {
        prompt: "Inject a clear large-scale shear eddy into the DNS field and verify that kinetic energy climbs identically in physical space and Fourier shells.",
        hint: "Increase the Shear Eddy Forcing control above zero to energize the low-wavenumber vortex, then drag the Shear Eddy handle across the vorticity panel.",
        check: (_sim, params) => Number(params.shearStrength ?? 0) >= 0.25,
        progressText: (sim, params) => {
          const s = Number(params.shearStrength ?? 0);
          const f = getField(sim, params);
          return `Shear forcing = ${s.toFixed(2)} · Parseval ∑E(k) = ${f.totalSpectralEnergy.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just verified energy conservation between real space and Fourier wavenumber space directly on a turbulent field. Injecting a large vortex boosts low-wavenumber energy on the left side of the spectrum while raising physical-space mean squared speed by the exact same amount (Parseval's theorem). Because turbulence pumps energy from large forcing scales down into small eddies, evaluating any neural simulator requires checking the entire spectrum rather than only coarse visual shapes.",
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
          body: "Step 1 injected a clean eddy into exact DNS turbulence where every wavenumber carried its full K41 energy. Now imagine training a deterministic neural network to jump ten timesteps ahead inside this chaotic box. While the wide background current stays fairly predictable, tiny high-$k$ eddies drift unpredictably in space.\n\nSuppose two equally likely future snapshots place the exact same sharp eddy half a wavelength apart: one puts clockwise spin $+\\omega$ at a point, while the other puts counterclockwise spin $-\\omega$ there. Minimizing squared pixel error (**MSE**) forces the network to output the **conditional mean** $\\mathbb{E}[u_{t+\\Delta t} \\mid u_t]$, averaging $+\\omega$ and $-\\omega$ straight to zero. That averaging artifact leaves wide $k = 1$ to $3$ flow intact while wiping out fine $k > 4$ energy.",
          callout: "MSE averages opposite plausible vortex phases together, preserving large background shapes while erasing small turbulent swirls.",
          presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, the deterministic **MSE** model shows what happens when a neural simulator minimizes average squared error on chaotic turbulence. Compare the muted, smoothed colors on the left against the crisp DNS swirls from Step 1, and inspect the right-hand spectrum: the red $E(k)$ curve matches the dashed K41 line at wide scales ($k = 1$ to $3$) before diving sharply downward for $k > 4$.\n\nWhy is this failure so dangerous in real engineering? Even when low-$k$ flow looks calm and plausible, erasing high-$k$ eddies destroys turbulent mixing, heat transfer, and aerodynamic wake drag, and feeding blurry predictions back into an autoregressive rollout makes the field die out completely. Drag the **Vorticity Probe** across the smoothed eddies to measure muted local spin $\\omega$, inspect the collapsed red spectrum tail, and answer the check below.",
      tryPrompt:
        "Drag the Vorticity Probe across the smoothed MSE eddies, inspect the red high-k spectral drop below K41, and answer the conceptual check.",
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
          "A deterministic neural PDE simulator trained with pixelwise MSE loss reproduces wide flow currents accurately, yet its energy spectrum $E(k)$ plunges far below the K41 reference at high wavenumbers ($k > 4$). What causes this spectral collapse?",
        options: [
          "Minimizing MSE outputs the conditional mean over chaotic, phase-shifted small eddies, canceling opposite $+\\omega$ and $-\\omega$ swirls into smooth blur",
          "MSE loss automatically applies an exact Leray divergence-free projection at every network layer",
          "MSE loss amplifies Kolmogorov cascade energy exponentially for $k > 10$ until the solver clips it",
          "MSE loss deletes the $k = 1$ large-scale background shear while preserving tiny vortices"
        ],
        correctIndex: 0,
        hint: "Think about what happens when you average two equally likely future fields whose tiny swirling vortices sit slightly out of phase.",
        explanation:
          "Because chaotic small-scale eddy positions become unpredictable over multi-step horizons, the Bayes-optimal MSE prediction is the ensemble conditional mean. Averaging phase-shifted $+\\omega$ and $-\\omega$ eddies cancels them out, erasing fine-scale energy and collapsing the high-$k$ tail of $E(k)$."
      },
      whyExplanation:
        "You just pinpointed the statistical root cause of blurry deterministic fluid surrogates. Whenever future small-eddy phases are uncertain, L2 regression hedges by averaging opposite swirls together, wiping out kinetic energy across the high-wavenumber tail. Replacing deterministic expectation with a generative sampler lets the model commit to one crisp, physically coherent turbulent realization instead of an impossible blurry average.",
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
          body: "Step 2 showed why deterministic MSE erases fine swirls. **Flow Matching (FM)** breaks out of that blurry average by treating turbulence forecasting as a generative transport problem: starting from random Gaussian noise $x_0$, it integrates a learned velocity ODE $dx_t / dt = v_\\theta(x_t, t)$ over a chosen budget of **NFE** (Neural Function Evaluations, or discrete solver steps) to land on one crisp eddy realization.\n\nWhy does an unconstrained flow still stumble when pushed to real-time speed? Because we want millisecond inference, we try taking only `2` coarse ODE steps. Those giant discrete steps overshoot the curved manifold of incompressible velocity fields, leaving an artificial **numerical volume leak** measured by root-mean-square divergence $\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$. Next, you will see how refining the ODE step budget shrinks that discretization leak before Step 4 solves it cleanly at just `2` NFE.",
          callout: "Few-step unconstrained Flow Matching brings sharp eddies back along K41 yet leaves an ODE discretization divergence leak.",
          presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "On screen right now, unconstrained **Flow Matching** runs at just `2` NFE. Compare both panels against Step 2: vivid small-scale vortices return across the vorticity map and the amber spectrum recovers the $-5/3$ slope cleanly. Yet look at the bottom-right divergence badge: $\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$ warns that coarse two-step ODE integration is leaking artificial volume across grid cells, violating incompressible mass conservation ($\\nabla\\cdot\\mathbf{u} = 0$).\n\nBefore introducing explicit physics projection in Step 4, test the brute-force numerical fix: refine the ODE integration by taking substantially more solver steps while dragging the **Vorticity Probe** across the field. Watch how smaller ODE step sizes shrink the divergence leak, while noting the real systems cost: every extra NFE multiplies inference latency linearly.",
      tryPrompt:
        "Refine unconstrained Flow Matching by increasing its ODE solver step budget substantially, and watch the RMS divergence leak shrink as step drift fades.",
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleControls: ["nfe", "model"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Shrink the unconstrained Flow Matching divergence leak by refining ODE integration with substantially more solver steps.",
        hint: "Raise the Flow Steps (NFE) slider well above the coarse two-step starting point and watch the ||∇·u||2 readout drop.",
        check: (_sim, params) => Number(params.nfe ?? 2) >= 5,
        progressText: (sim, params) => {
          const nfe = clamp(Math.round(Number(params.nfe ?? 2)), 1, 8);
          const f = getField(sim, params);
          return `Flow steps NFE = ${nfe} · ||∇·u||₂ = ${f.divL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just observed the classic accuracy-versus-latency tradeoff of unconstrained generative PDE samplers. Probability-flow transport completely solves MSE spectral collapse by sampling crisp turbulent realizations along the K41 slope, yet coarse ODE steps drift off the divergence-free physical manifold. Adding more NFE steps shrinks that numerical leak, but multiplying forward passes makes real-time fluid rollouts expensive unless physics constraints enter directly.",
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
          body: "Step 3 reduced divergence leaks only by spending extra neural evaluations per timestep. Can we achieve exact volume conservation while keeping our fast `2`-NFE budget? The **Helmholtz-Hodge decomposition** proves that every vector field splits orthogonally into two parts: pure swirling incompressible eddies plus a curl-free pressure-gradient leak $\\nabla p$ that carries 100 percent of the divergence error.\n\n**Leray projection** $\\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})$ computes a fast Poisson solve (written with the inverse Laplacian $\\Delta^{-1}$) on the divergence $\\nabla\\cdot\\mathbf{u}$ and subtracts *only* that fake gradient leak, leaving every swirling eddy completely sharp. **Physics-Based Flow Matching (PBFM)** combines PDE residual alignment (controlled by weight $\\lambda$) with Leray projection during generation, while related **Conservative Flux Operators (CFO)** bake exact face-flux conservation straight into unstructured mesh operators.",
          callout: "Leray projection removes only the curl-free divergence leak via a fast Poisson solve without blurring rotational eddies.",
          presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
          visibleLayers: ["vorticity", "spectrum"],
          focusHandles: [],
          hudIndices: [0, 1, 2],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now test **PBFM** locked at a lean `2`-NFE step budget. Right now PDE and Leray guidance starts completely disabled ($\\lambda = 0$), so the field behaves just like unconstrained raw Flow Matching with a red divergence-leak warning. Notice how this gives us an apples-to-apples test of physics guidance at identical neural compute.\n\nEngage **PDE / Leray Guidance** until the Helmholtz-Hodge correction drives the RMS divergence leak $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ virtually to zero while keeping the green spectrum locked cleanly onto the dashed K41 $-5/3$ line. You can also drag the **Vorticity Probe** across the swirling cores to confirm local divergence stays near zero everywhere without softening a single fine vortex.",
      tryPrompt:
        "Keep the lean two-step flow budget and strengthen PDE / Leray guidance until the divergence leak essentially vanishes while the green spectrum stays locked on K41.",
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleControls: ["lambdaPhys", "nfe"],
      visibleLayers: ["vorticity", "spectrum"],
      focusHandles: ["probe"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Eliminate the divergence volume leak at two solver steps by engaging strong PDE residual guidance and Leray projection while preserving the turbulent cascade.",
        hint: "Raise the PDE / Leray Guidance (λ) slider until the ||∇·u||2 readout drops close to zero and turns green at 2 NFE.",
        check: (sim, params) =>
          Number(params.lambdaPhys ?? 0) >= 1.0 && getField(sim, params).divL2 < 0.01,
        progressText: (sim, params) => {
          const lam = Number(params.lambdaPhys ?? 0);
          const f = getField(sim, params);
          return `Guidance λ = ${lam.toFixed(1)} · ||∇·u||₂ = ${f.divL2.toFixed(3)}`;
        }
      },
      whyExplanation:
        "You just resolved the speed-versus-conservation tradeoff of generative fluid modeling. Pairing PDE residual alignment with orthogonal Leray projection strips out the curl-free compressible leak without touching rotational vorticity, achieving both exact ∇·u = 0 mass conservation and a full Kolmogorov -5/3 energy cascade in only two neural evaluations instead of dozens.",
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
      title: "3D K41 vs 2D Kraichnan Energy Cascades",
      question:
        "On a log-log turbulent energy spectrum $E(k)$, what slope characterizes the 3D Kolmogorov K41 inertial subrange, and how does real 2D turbulence differ?",
      options: [
        "Energy rises as $k^{+5/3}$ in 3D because microscopic eddies store more energy than large currents",
        "3D turbulence follows $E(k) \\propto k^{-5/3}$ from forward vortex stretching, whereas 2D lacks vortex stretching and conserves enstrophy to yield a steeper $k^{-3}$ forward enstrophy range",
        "Both 2D and 3D turbulence flatten to white noise $k^0$ across all wavenumbers",
        "Energy drops vertically to zero at wavenumber $k = 2$ once viscosity turns on"
      ],
      correctIndex: 1,
      hint: "Compare the slope of the dashed K41 reference line against what happens when 3D vortex stretching vanishes in 2D.",
      explanation:
        "In 3D turbulence, vortex stretching carries kinetic energy downward from large eddies to tiny dissipative scales along $E(k) \\propto k^{-5/3}$. In 2D flows, vortex stretching vanishes identically and enstrophy conservation drives a steeper $k^{-3}$ forward enstrophy cascade alongside an inverse $k^{-5/3}$ energy cascade.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q2-parseval",
      title: "Verifying Turbulence Spectra With Parseval",
      question:
        "An engineer computes a 2D discrete Fourier energy spectrum $E(k)$ from a simulated velocity field $\\mathbf{u}$. What exact identity does Parseval's theorem verify?",
      options: [
        "That vorticity $\\omega$ equals zero everywhere inside the periodic box",
        "That two-step Flow Matching runs with fewer GPU flops than deterministic MSE",
        "That mean squared velocity in real space ($\\sum|\\mathbf{u}|^2 / N^2$) equals total kinetic energy summed across all Fourier wavenumber shells ($\\sum E(k)$)",
        "That RMS divergence $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ equals the Kolmogorov constant $C_K$"
      ],
      correctIndex: 2,
      hint: "Look at the Parseval check comparing the spatial velocity sum against the summed spectral shells.",
      explanation:
        "Parseval's theorem proves that the unitary Fourier transform preserves inner products and total kinetic energy exactly between physical grid space and wavenumber shells, providing an airtight normalization check whenever plotting turbulence spectra.",
      presetPatch: { model: "dns", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q3-mse-diagnostic",
      title: "Recognizing MSE Spectral Collapse on E(k)",
      question:
        "A colleague presents a fast deterministic MSE turbulence surrogate whose large-scale weather pattern looks reasonable at first glance. Which signature on the log-log $E(k)$ chart exposes spectral collapse?",
      options: [
        "A flat horizontal plateau hovering above the K41 line at high wavenumber $k = 14$",
        "An exact overlap with the DNS spectrum across every wavenumber from $k = 1$ to $14$",
        "A steep drop at $k = 1$ paired with an upward spike for $k > 4$",
        "Close agreement at low $k$ (wide predictable currents) paired with a plunging tail far below the dashed $k^{-5/3}$ line at high $k$ where fine eddies averaged away"
      ],
      correctIndex: 3,
      hint: "Compare the left side (low $k$) versus the right side (high $k$) of the red MSE spectrum curve.",
      explanation:
        "Large background currents stay predictable over short horizons, so MSE matches low $k$ well. Fine high-$k$ eddies shift phase chaotically, so predicting their conditional mean cancels them out and collapses the right tail of $E(k)$ beneath K41.",
      presetPatch: { model: "mse", nfe: 4, lambdaPhys: 1.2, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 1]
    },
    {
      id: "lab13-q4-nfe-vs-leray",
      title: "Fixing Divergence Without Blowing Up NFE",
      question:
        "Unconstrained Flow Matching at 2 NFE draws crisp multi-scale eddies yet leaks artificial divergence ($\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$). How does PBFM eliminate that leak without spending 50 slow ODE steps?",
      options: [
        "By combining PDE residual guidance $\\lambda$ with orthogonal Leray projection $\\mathbb{P}\\mathbf{u} = \\mathbf{u} - \\nabla\\Delta^{-1}(\\nabla\\cdot\\mathbf{u})$ to remove only the curl-free leak while keeping eddies sharp",
        "By switching the generative loss back to deterministic pixelwise MSE averaging",
        "By smoothing the output with a heavy Gaussian blur kernel after step 2",
        "By zeroing out vorticity $\\omega = 0$ everywhere inside the domain"
      ],
      correctIndex: 0,
      hint: "Recall what Helmholtz-Hodge component Leray projection subtracts and which rotational component it leaves completely untouched.",
      explanation:
        "Leray projection is an orthogonal Helmholtz-Hodge operator that solves a fast Poisson equation to subtract solely the curl-free compressible leak ($\\nabla\\cdot\\mathbf{u}$) while leaving rotational turbulent swirls intact, enforcing strict conservation at just 2 to 4 NFE.",
      presetPatch: { model: "pbfm", nfe: 2, lambdaPhys: 1.4, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [1, 2]
    },
    {
      id: "lab13-q5-divergence-risk",
      title: "Why Non-Zero Divergence Ruins Multi-Step Rollouts",
      question:
        "Suppose a fast neural fluid generator produces visually crisp vortices with a small non-zero divergence error $\\|\\nabla\\cdot\\mathbf{u}\\|_2 > 0$. Why is that tiny leak unacceptable during multi-step incompressible rollouts?",
      options: [
        "Because positive divergence reduces GPU memory bandwidth during inference",
        "Because $\\nabla\\cdot\\mathbf{u} \\neq 0$ artificially creates or destroys fluid mass inside grid cells, injecting spurious pressure sources that destabilize autoregressive rollouts",
        "Because incompressible water freezes into a rigid solid whenever $\\nabla\\cdot\\mathbf{u}$ exceeds zero",
        "Because Leray projection injects artificial viscosity proportional to $k^3$"
      ],
      correctIndex: 1,
      hint: "Remember Gauss's divergence theorem: non-zero $\\nabla\\cdot\\mathbf{u}$ means more fluid flows out of a cell than flows in.",
      explanation:
        "In incompressible Navier-Stokes flow, $\\nabla\\cdot\\mathbf{u} = 0$ enforces exact local mass conservation. Even modest divergence errors act as phantom fluid sources and sinks that corrupt the elliptic pressure field and compound exponentially across rollout steps.",
      presetPatch: { model: "fm_raw", nfe: 2, lambdaPhys: 0.0, shearStrength: 0.35 },
      visibleLayers: ["vorticity", "spectrum"],
      hudIndices: [0, 2]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-blur-problem",
      slideId: "intro-1-blur-problem",
      title: "Vorticity-Streamfunction Formulation and DNS Resolution Cost",
      category: "theory",
      formula:
        "\\omega = \\nabla \\times \\mathbf{u} = \\frac{\\partial v}{\\partial x} - \\frac{\\partial u}{\\partial y}, \\qquad N_{\\text{DNS,3D}} \\sim \\mathrm{Re}^{9/4}",
      markdown:
        "Vorticity $\\omega$ measures twice the local angular rotation rate of fluid parcels, isolating coherent spinning eddies cleanly from uniform translation [@pope2000]. Resolving every eddy from the largest integral length $L$ down to the Kolmogorov viscous cutoff $\\eta = (\\nu^3/\\varepsilon)^{1/4}$ scales 3D **Direct Numerical Simulation (DNS)** grid points as $(L/\\eta)^3 \\sim \\mathrm{Re}^{9/4}$ [@pope2000]. That explosive scaling motivates learned generative turbulence surrogates that sample unresolved fine scales cheaply [@thuerey2021pbdl].",
      citations: ["pope2000", "thuerey2021pbdl"]
    },
    {
      id: "dd-intro-2-k41-spectrum",
      slideId: "intro-2-k41-spectrum",
      title: "3D Kolmogorov K41 (-5/3) vs 2D Kraichnan (-3 / -5/3) Cascades",
      category: "theory",
      formula:
        "E_{\\text{3D}}(k) = C_K\\,\\varepsilon^{2/3}\\,k^{-5/3}, \\qquad E_{\\text{2D}}(k) \\sim \\begin{cases} k^{-5/3} & \\text{(inverse energy)} \\\\ k^{-3} & \\text{(forward enstrophy)} \\end{cases}",
      markdown:
        "By dimensional analysis on energy dissipation rate $\\varepsilon$ (units $\\text{m}^2/\\text{s}^3$) and wavenumber $k$ ($\\text{m}^{-1}$), Kolmogorov's 1941 theory predicts the universal 3D inertial subrange $E(k) = C_K \\varepsilon^{2/3} k^{-5/3}$ driven by vortex stretching $\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u}$ [@pope2000]. In strictly 2D Navier-Stokes, $\\boldsymbol{\\omega}\\cdot\\nabla\\mathbf{u} \\equiv 0$ conserves enstrophy $Z = \\frac{1}{2}\\int \\omega^2\\,dA$, producing Kraichnan's dual cascade: energy moves upscale at $k^{-5/3}$ while enstrophy cascades downscale at $k^{-3}$ [@pope2000].",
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
        "For any random Fourier mode $\\hat{u}(k) = A_k e^{i\\phi_k}$ with uncertain phase $\\phi_k$, the conditional mean $\\mathbb{E}[\\hat{u}(k) \\mid u_0]$ shrinks in amplitude by the phase coherence factor $|\\mathbb{E}[e^{i\\phi_k}]| \\le 1$ [@thuerey2021pbdl]. By the law of total variance, the energy missing from the MSE prediction equals exactly the conditional variance $\\operatorname{Var}(\\hat{u}(k) \\mid u_0)$. Because chaotic phase decorrelation accelerates with wavenumber $k$, deterministic MSE acts as an unavoidable low-pass filter on turbulence [@kohl2023acdm; @gencfd2024].",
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
        "**Flow Matching** trains a neural velocity field $v_\\theta(x_t, t)$ to follow straight optimal-transport paths from Gaussian noise $x_0 \\sim \\mathcal{N}(0, I)$ to sharp data fields $x_1$ [@lipman2023]. Unlike stochastic diffusion SDEs [@ho2020; @song2021], straighter probability-flow ODE paths need far fewer evaluations. Yet even if every training target $x_1$ satisfies $\\nabla\\cdot x_1 = 0$, finite Euler or Heun steps with step size $\\Delta t = 1 / \\text{NFE}$ accumulate local truncation error $O(\\Delta t^p)$ off the divergence-free subspace [@gencfd2024; @pbfm2026].",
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
        "Naively adding a PDE residual penalty $\\|\\mathcal{R}(\\hat{x}_1)\\|^2$ to flow matching often causes gradient conflict because clean-data estimates $\\hat{x}_1$ are noisy at small $t$. **PBFM** resolves this conflict via temporal unrolling and orthogonal residual alignment, paired with **Leray projection** onto divergence-free fields [@pbfm2026]. On irregular engineering meshes, **Conservative Flux Operators (CFO)** complement this approach by predicting antisymmetric face fluxes so discrete mass and momentum telescope to machine precision [@cfo2025].",
      citations: ["pbfm2026", "cfo2025"]
    },
    {
      id: "dd-step-1-kolmogorov-cascade",
      slideId: "kolmogorov-cascade",
      title: "Parseval Energy Identity on Discrete 2D Periodic Grids",
      category: "theory",
      formula:
        "\\frac{1}{N^2}\\sum_{i=0}^{N-1}\\sum_{j=0}^{N-1} |\\mathbf{u}_{i,j}|^2 = \\sum_{k_x, k_y} |\\hat{\\mathbf{u}}(k_x, k_y)|^2 = \\sum_{k} E(k)",
      markdown:
        "On an $N \\times N$ periodic box, the discrete Fourier transform is unitary up to the $1/N^2$ normalization factor. Summing spectral energy $|\\hat{\\mathbf{u}}(\\mathbf{k})|^2$ inside concentric radial shells $k - \\frac{1}{2} \\le |\\mathbf{k}| < k + \\frac{1}{2}$ gives the isotropic 1D shell spectrum $E(k)$ [@pope2000]. Checking that $\\sum E(k)$ equals spatial kinetic energy $\\frac{1}{N^2}\\sum |\\mathbf{u}|^2$ to machine precision catches FFT scaling bugs and windowing leaks immediately [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-bridge-dns-to-mse",
      slideId: "bridge-dns-to-mse",
      title: "Eddy Turnover Timescale and Chaotic Phase Decorrelation",
      category: "theory",
      formula:
        "\\tau(k) \\sim \\varepsilon^{-1/3} k^{-2/3}, \\qquad \\tau(k_{\\text{small}}) \\ll \\tau(k_{\\text{large}})",
      markdown:
        "In Kolmogorov turbulence, the **eddy turnover time** $\\tau(k) \\sim \\varepsilon^{-1/3} k^{-2/3}$ shrinks rapidly as wavenumber $k$ increases [@pope2000]. Large eddies ($k = 1$) stay coherent for many solver steps, while tiny eddies ($k = 10$) overturn and randomize their spatial phases several times over the same horizon. This multiscale predictability gap explains why deterministic autoregressive rollouts stay accurate at low $k$ while collapsing rapidly at high $k$ [@kohl2023acdm].",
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
        "When an MSE-trained neural operator slightly damps high-$k$ amplitude by a factor $\\alpha(k) < 1$ per step, rolling the model out autoregressively compounds the damping exponentially as $\\alpha(k)^n$ [@kohl2023acdm]. Worse, draining small-scale energy alters nonlinear triad interactions $\\mathbf{u}\\cdot\\nabla\\mathbf{u}$ that feed back into large scales, causing mean flow drift or spurious blowup. Conditional diffusion and flow-matching models break this decay by sampling from the full conditional distribution $p(u_{t+\\Delta t} \\mid u_t)$ [@gencfd2024; @thuerey2021pbdl].",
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
        "**GenCFD** demonstrated that conditional score-based diffusion models capture accurate 3D turbulent energy spectra, skewness, and spatial correlations where deterministic surrogates fail [@gencfd2024; @song2021]. Switching from curved variance-preserving diffusion trajectories to straight conditional **Flow Matching** paths lowers the required NFE from `20` to `50` steps down to `2` to `8` steps, making generative turbulence viable inside real-time engineering loops [@lipman2023; @pbfm2026].",
      citations: ["gencfd2024", "song2021", "lipman2023", "pbfm2026"]
    },
    {
      id: "dd-step-3-fm-divergence",
      slideId: "fm-divergence",
      title: "Why Linear Combinations of Divergence-Free Fields Still Leak Under Nonlinear Steps",
      category: "theory",
      formula:
        "\\nabla\\cdot\\mathbf{u}_{n+1} = \\nabla\\cdot\\mathbf{u}_n + \\Delta t\\,\\nabla\\cdot v_\\theta(\\mathbf{u}_n, t_n) \\neq 0",
      markdown:
        "Although the divergence-free subspace $\\{\\mathbf{u} : \\nabla\\cdot\\mathbf{u} = 0\\}$ is a linear vector space, an unconstrained neural network $v_\\theta(\\mathbf{x}, t)$ trained solely with L2 velocity-matching loss does not guarantee $\\nabla\\cdot v_\\theta \\equiv 0$ pointwise [@pbfm2026]. Small residual divergence in $v_\\theta$ is magnified by large discrete step sizes $\\Delta t = 1/\\text{NFE}$. Raising NFE shrinks integration error on curved probability-flow paths yet still cannot drive $\\|\\nabla\\cdot\\mathbf{u}\\|_2$ strictly to zero without explicit projection [@chorin1968; @pbfm2026].",
      citations: ["pbfm2026", "chorin1968"]
    },
    {
      id: "dd-bridge-fm-to-pbfm",
      slideId: "bridge-fm-to-pbfm",
      title: "Chorin's Projection Method and Spectral Poisson Inversion",
      category: "theory",
      formula:
        "\\Delta p = \\nabla\\cdot\\mathbf{u}^*, \\qquad \\widehat{\\mathbb{P}\\mathbf{u}}(\\mathbf{k}) = \\left(\\mathbf{I} - \\frac{\\mathbf{k}\\mathbf{k}^\\top}{|\\mathbf{k}|^2}\\right)\\hat{\\mathbf{u}}(\\mathbf{k})",
      markdown:
        "Chorin's projection method enforces incompressibility by solving the pressure Poisson equation $\\Delta p = \\nabla\\cdot\\mathbf{u}^*$ and subtracting $\\nabla p$ [@chorin1968]. In Fourier space on a periodic box, the Leray projector $\\mathbb{P}$ is simply the rank-deficient matrix $\\mathbf{I} - \\mathbf{k}\\mathbf{k}^\\top / |\\mathbf{k}|^2$ applied independently at each wavenumber $\\mathbf{k}$ in $O(N\\log N)$ time. Because $\\mathbf{k}\\times(\\mathbf{k}\\hat{p}) \\equiv \\mathbf{0}$, projection preserves vorticity $\\omega = \\nabla\\times\\mathbf{u}$ identically with zero numerical blurring [@chorin1968; @ferziger2020].",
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
        "Applying Leray projection only as a post-processing hack to a poor raw sample can distort correlations between pressure, velocity, and boundary layers. **PBFM** aligns the learned velocity field itself with the PDE residual $\\mathcal{R}(\\hat{x}_1)$ during training (controlled by $\\lambda$), so the `2`-NFE ODE lands right next to the physical manifold where final Leray projection makes only a tiny, clean orthogonal correction [@pbfm2026]. Together with face-conservative architectures like **CFO** [@cfo2025], this delivers fast, stable, physically exact generative CFD.",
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
