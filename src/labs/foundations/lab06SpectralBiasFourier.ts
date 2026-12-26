import React from "react";
import {
  PALETTE,
  clamp,
  drawArrow,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused
} from "../../components/canvasPrimitives";
import {
  type MlpArch,
  type SpectralMlpResult,
  type SpectralParams,
  solveSpectralLab,
  targetShockFunction
} from "../../sim/foundationsPdeMech";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  LabRenderState,
  PointerCtx,
  SafeRect
} from "../../types/lab";

interface LayerFlags {
  curve: boolean;
  fft: boolean;
  vane: boolean;
}

export interface Lab06Sim {
  probeX: number;
  rffSigma: number;
  vaneProbeX: number;
  lastParamSigma: number;
  res: SpectralMlpResult;
  lastKey: string;
  activeLayers: LayerFlags;
}

function getCompareView(params: LabParams): "both" | "relu" | "rff" {
  const raw = String(params.archView ?? "both");
  if (raw === "relu" || raw === "rff") return raw;
  return "both";
}

function syncFromParams(sim: Lab06Sim, params: LabParams): void {
  const pSigma = clamp(Number(params.rffSigma ?? 5.5), 0.5, 18);
  if (Math.abs(pSigma - sim.lastParamSigma) > 1e-6) {
    sim.rffSigma = pSigma;
    sim.lastParamSigma = pSigma;
  }
}

function toSpectralParams(sim: Lab06Sim, params: LabParams): SpectralParams {
  syncFromParams(sim, params);
  const arch: MlpArch = getCompareView(params) === "relu" ? "relu" : "rff";
  return {
    arch,
    rffSigma: sim.rffSigma,
    cadJitter: clamp(Number(params.cadJitter ?? 0.0), 0, 0.14),
    trainEpochs: clamp(Math.round(Number(params.trainEpochs ?? 240)), 20, 400),
    lr: Number(params.lr ?? 0.03),
    vaneCamber: clamp(Number(params.vaneCamber ?? 0.12), 0.03, 0.2),
    probeX: sim.vaneProbeX,
    useGeoConditioning: Boolean(params.useGeoConditioning ?? false)
  };
}

function ensureResult(sim: Lab06Sim, params: LabParams): SpectralMlpResult {
  const sp = toSpectralParams(sim, params);
  const key = [
    sp.rffSigma.toFixed(2),
    sp.cadJitter.toFixed(3),
    sp.trainEpochs,
    sp.lr.toFixed(3),
    sp.vaneCamber.toFixed(3),
    sp.probeX.toFixed(3),
    sp.useGeoConditioning ? "1" : "0"
  ].join("|");
  if (key !== sim.lastKey) {
    sim.res = solveSpectralLab(sp);
    sim.lastKey = key;
  }
  return sim.res;
}

interface Lab06Layout {
  topFrame: { x: number; y: number; w: number; h: number };
  topPlot: { x: number; y: number; w: number; h: number; yMin: number; yMax: number; legendY: number };
  botLeftFrame: { x: number; y: number; w: number; h: number };
  fftPlot: { x: number; y: number; w: number; h: number };
  sigmaRail: { x: number; y: number; w: number };
  botRightFrame: { x: number; y: number; w: number; h: number };
  vanePlot: { x: number; y: number; w: number; h: number; yMin: number; yMax: number };
}

function getPanelFrameInner(box: { x: number; y: number; w: number; h: number }): {
  x: number;
  y: number;
  w: number;
  h: number;
} {
  const isCompactH = box.h < 148;
  const isNarrowW = box.w < 460;
  const pad = isCompactH || isNarrowW ? (isCompactH ? 8 : 10) : 12;
  const headerH = isCompactH ? 22 : isNarrowW ? 38 : 34;
  return {
    x: box.x + pad,
    y: box.y + headerH,
    w: Math.max(20, box.w - pad * 2),
    h: Math.max(20, box.h - headerH - pad)
  };
}

function getLayerFlags(state: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }): LayerFlags {
  return {
    curve: hasLayer(state, "curve"),
    fft: hasLayer(state, "fft"),
    vane: hasLayer(state, "vane")
  };
}

function computeLayout(safe: SafeRect, layers: LayerFlags, topLegendRows = 1): Lab06Layout {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(200, safe.w - pad * 2);
  const h = Math.max(150, safe.h - pad * 2);
  const gap = safe.h < 340 ? 8 : 12;

  const onlyCurve = layers.curve && !layers.fft && !layers.vane;
  const curveAndFft = layers.curve && layers.fft && !layers.vane;
  const onlyVane = !layers.curve && !layers.fft && layers.vane;
  const stackThree = layers.curve && layers.fft && layers.vane && (safe.w < 560 || safe.w < safe.h * 0.95);

  const topH = onlyCurve
    ? h
    : stackThree
    ? Math.max(96, Math.round((h - gap * 2) * 0.38))
    : curveAndFft
    ? Math.round((h - gap) * 0.56)
    : Math.round((h - gap) * 0.52);
  const botH = stackThree
    ? Math.max(82, Math.round((h - topH - gap * 2) * 0.5))
    : Math.max(110, h - topH - gap);

  const topFrame = { x: x0, y: y0, w, h: topH };
  const topInner = getPanelFrameInner(topFrame);
  const legendBand = topLegendRows > 1 ? 38 : 22;
  const topBoxY = topInner.y + 2;
  const topBoxH = Math.max(36, topInner.h - 18);
  const clampedLegendBand = Math.min(legendBand, Math.max(16, topBoxH * 0.36));
  const topPlot = {
    x: topInner.x + 28,
    y: topBoxY + clampedLegendBand,
    w: Math.max(80, topInner.w - 36),
    h: Math.max(26, topBoxH - clampedLegendBand),
    yMin: -1.35,
    yMax: 1.35,
    legendY: topBoxY + 2
  };

  const botY = curveAndFft || layers.curve ? topFrame.y + topFrame.h + gap : y0;
  const leftW = curveAndFft || stackThree ? w : Math.round((w - gap) * 0.53);
  const rightW = onlyVane || stackThree ? w : w - gap - leftW;

  const botLeftFrame = {
    x: x0,
    y: botY,
    w: leftW,
    h: botH
  };
  const botRightFrame = onlyVane
    ? { x: x0, y: y0, w, h }
    : stackThree
    ? { x: x0, y: botY + botH + gap, w, h: Math.max(80, h - topH - botH - gap * 2) }
    : { x: x0 + leftW + gap, y: botY, w: rightW, h: botH };

  const blInner = getPanelFrameInner(botLeftFrame);
  const fftPlot = {
    x: blInner.x + 28,
    y: blInner.y + 2,
    w: Math.max(70, blInner.w - 34),
    h: Math.max(28, blInner.h - 42)
  };
  const sigmaRail = {
    x: fftPlot.x + 24,
    y: botLeftFrame.y + botLeftFrame.h - 15,
    w: Math.max(50, fftPlot.w - 32)
  };

  const brInner = getPanelFrameInner(botRightFrame);
  const vanePlot = {
    x: brInner.x + (onlyVane ? 10 : 4),
    y: brInner.y + 4,
    w: Math.max(80, brInner.w - (onlyVane ? 20 : 8)),
    h: Math.max(48, brInner.h - (onlyVane ? 36 : 30)),
    yMin: -0.52,
    yMax: 0.52
  };

  return {
    topFrame,
    topPlot,
    botLeftFrame,
    fftPlot,
    sigmaRail,
    botRightFrame,
    vanePlot
  };
}

function mapTopX(p: Lab06Layout["topPlot"], x: number): number {
  return p.x + clamp(x, 0, 1) * p.w;
}

function mapTopY(p: Lab06Layout["topPlot"], y: number): number {
  const t = (clamp(y, p.yMin, p.yMax) - p.yMin) / (p.yMax - p.yMin);
  return p.y + (1 - t) * p.h;
}

function mapVaneX(p: Lab06Layout["vanePlot"], x: number): number {
  return p.x + clamp(x, 0, 1) * p.w;
}

function mapVaneY(p: Lab06Layout["vanePlot"], y: number): number {
  const t = (y - p.yMin) / (p.yMax - p.yMin);
  return p.y + (1 - t) * p.h;
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab06Sim>): DragHandle[] {
  const layers = getLayerFlags(state);
  state.sim.activeLayers = layers;
  const view = getCompareView(state.params);
  const topLegendRows = view === "both" && safe.w < 460 ? 2 : 1;
  const layout = computeLayout(safe, layers, topLegendRows);
  const { topPlot, sigmaRail, vanePlot } = layout;

  const out: DragHandle[] = [];

  if (layers.curve) {
    const pyVal = targetShockFunction(state.sim.probeX);
    out.push({
      id: "probeX",
      x: mapTopX(topPlot, state.sim.probeX),
      y: mapTopY(topPlot, pyVal),
      radius: 8,
      label: `x=${state.sim.probeX.toFixed(2)}`
    });
  }

  if (layers.fft) {
    const sigT = (state.sim.rffSigma - 0.5) / (18 - 0.5);
    out.push({
      id: "sigmaScale",
      x: sigmaRail.x + clamp(sigT, 0, 1) * sigmaRail.w,
      y: sigmaRail.y,
      radius: 8,
      label: `σ=${state.sim.rffSigma.toFixed(1)}`
    });
  }

  if (layers.vane) {
    out.push({
      id: "vaneProbe",
      x: mapVaneX(vanePlot, state.sim.vaneProbeX),
      y: mapVaneY(vanePlot, 0),
      radius: 8,
      label: `x_c=${state.sim.vaneProbeX.toFixed(2)}`
    });
  }

  return out;
}

const Lab06Inspector: React.FC<LabInspectorProps<Lab06Sim>> = ({ sim, params }) => {
  const h = React.createElement;
  const res = ensureResult(sim, params);
  const useGeo = Boolean(params.useGeoConditioning ?? false);

  const svgW = 264;
  const svgH = 92;
  const padL = 30;
  const padR = 10;
  const padT = 12;
  const padB = 20;
  const pw = svgW - padL - padR;
  const ph = svgH - padT - padB;

  const reluLogs = res.relu.mseHistory.map((m) => Math.log10(Math.max(1e-5, m)));
  const rffLogs = res.rff.mseHistory.map((m) => Math.log10(Math.max(1e-5, m)));
  const lMax = 0.5;
  const lMin = -4.5;

  const toPath = (arr: number[]) => {
    const stride = Math.max(1, Math.floor(arr.length / 48));
    const pts: string[] = [];
    for (let i = 0; i < arr.length; i += stride) {
      const px = padL + (i / Math.max(1, arr.length - 1)) * pw;
      const t = (arr[i] - lMin) / (lMax - lMin);
      const py = padT + (1 - t) * ph;
      pts.push(`${pts.length === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const vane = res.vane;
  const testRatio = res.rff.testMse / Math.max(1e-6, res.rff.trainMse);
  const ringingTrap = Number(params.cadJitter ?? 0) > 0.015 && sim.rffSigma > 11 && testRatio > 1.5;

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 9 } },
    h(
      "div",
      {
        style: {
          display: "flex",
          justifyContent: "space-between",
          fontSize: 10,
          fontWeight: 600,
          color: PALETTE.sub
        }
      },
      h("span", null, "Live Training MSE (log₁₀): ReLU vs RFF"),
      h(
        "span",
        {
          style: {
            fontFamily: "ui-monospace, monospace",
            color: ringingTrap ? PALETTE.red : PALETTE.blue
          }
        },
        ringingTrap ? "Jitter Ringing!" : `RFF ${res.rff.testMse.toExponential(1)}`
      )
    ),
    h(
      "svg",
      { viewBox: `0 0 ${svgW} ${svgH}`, width: "100%", style: { display: "block" } },
      h(
        "defs",
        null,
        h(
          "clipPath",
          { id: "lab06-mse-clip" },
          h("rect", { x: padL, y: padT, width: pw, height: ph })
        )
      ),
      h("rect", {
        x: padL,
        y: padT,
        width: pw,
        height: ph,
        rx: 4,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h(
        "g",
        { clipPath: "url(#lab06-mse-clip)" },
        h("path", { d: toPath(reluLogs), fill: "none", stroke: PALETTE.orange, strokeWidth: 2 }),
        h("path", { d: toPath(rffLogs), fill: "none", stroke: PALETTE.blue, strokeWidth: 2.2 })
      ),
      h("text", { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, lMax.toFixed(1)),
      h("text", { x: padL - 4, y: padT + ph, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, lMin.toFixed(1)),
      h(
        "text",
        { x: padL + pw * 0.5, y: svgH - 4, textAnchor: "middle", fontSize: 8, fill: PALETTE.mute },
        `${res.rff.mseHistory.length} Adam Epochs (Width 24 MLP)`
      )
    ),
    h(
      "div",
      { style: { borderTop: `1px solid ${PALETTE.line}`, paddingTop: 7, fontSize: 10, color: PALETTE.sub } },
      h(
        "div",
        { style: { display: "flex", justifyContent: "space-between", marginBottom: 4, fontWeight: 600 } },
        h("span", null, "2-Vane Non-Uniqueness (Identical x, y, sdf)"),
        h(
          "span",
          { style: { fontFamily: "ui-monospace, monospace", color: useGeo ? PALETTE.green : PALETTE.red } },
          useGeo ? `Geo Err ${vane.geoMlpError.toFixed(2)}` : `Local Err ${vane.localMlpError.toFixed(2)}`
        )
      ),
      h(
        "div",
        {
          style: {
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            gap: 6,
            fontFamily: "ui-monospace, monospace",
            fontSize: 9.5
          }
        },
        h(
          "div",
          { style: { background: "#fff7ed", border: `1px solid ${PALETTE.orange}55`, borderRadius: 6, padding: "4px 6px" } },
          h("div", { style: { color: PALETTE.orange, fontWeight: 700 } }, "Pressure Side P₊"),
          h("div", null, `True Cp: +${vane.cpPressureTrue.toFixed(2)}`),
          h("div", null, `Pred Cp: ${(useGeo ? vane.cpGeoPressurePred : vane.cpMlpLocalOnly).toFixed(2)}`)
        ),
        h(
          "div",
          { style: { background: "#eff6ff", border: `1px solid ${PALETTE.blue}55`, borderRadius: 6, padding: "4px 6px" } },
          h("div", { style: { color: PALETTE.blue, fontWeight: 700 } }, "Suction Side P₋"),
          h("div", null, `True Cp: ${vane.cpSuctionTrue.toFixed(2)}`),
          h("div", null, `Pred Cp: ${(useGeo ? vane.cpGeoSuctionPred : vane.cpMlpLocalOnly).toFixed(2)}`)
        )
      )
    )
  );
};

export const lab06SpectralBiasFourier: LabDefinition<Lab06Sim> = {
  slug: "spectral-bias-fourier-features",
  code: "0.6",
  pillarId: "foundations",
  title: "Spectral Bias, Fourier Features & Non-Uniqueness",
  shortTitle: "Spectral Bias & RFF",
  subtitle:
    "Live 24-unit coordinate MLP (Plain ReLU NTK bias vs Random Fourier Features), CAD coordinate jitter ringing, and 2-vane camber non-uniqueness without global geometry conditioning.",
  tags: ["ML Architecture", "Physics Theory", "Foundational"],
  previewKind: "spectral",
  controlsSummary: "Drag Probe x, RFF Scale σ & Vane Chord x_c · Tune CAD Jitter δ & Geo Conditioning",
  landmarkPapers: ["tancik2020fourier", "li2021fno", "czarnecki2017", "geotransolver2025"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-1-setup",
      kicker: "Problem Setup",
      title: "1. Why Neural PDE Surrogates Blur Sharp Pressure Shocks",
      body: "Imagine high-speed air rushing down a shock tube or over a supersonic jet wing. In real aerodynamics, pressure stays flat upstream, jumps abruptly across a razor-thin shock wave, and then rings softly in a trailing wake. On screen right now is a 1D slice of that pressure profile across normalized position $x \\in [0, 1]$, where the dashed black curve is exact physical truth with a steep shock at $x = 0.38$.\n\nTo replace slow numerical PDE solvers during design loops, engineers train fast neural surrogates. The solid orange curve is a live 24-unit **coordinate MLP** (a neural network mapping raw position $x$ directly to predicted value $\\hat{y}(x)$), fitted to `64` sample points with the **Adam** gradient optimizer. The HUD tracks `ReLU Test MSE`, the average squared error against dense clean ground truth. Notice how the orange curve captures the broad tilt quickly yet smears straight across the sharp $x = 0.38$ shock. That blurring is not real physical viscosity; it is a neural training artifact called **spectral bias**, which we diagnose next.",
      callout:
        "Orange Plain ReLU captures the broad slope quickly yet smears across the sharp $x = 0.38$ shock, a neural training artifact rather than fluid viscosity.",
      presetPatch: {
        archView: "relu",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.44, ny: 0.48 }
    },
    {
      id: "intro-2-spectral-bias",
      kicker: "Frequency Bias",
      title: "2. Reading the FFT Error Spectrum: Why Sharp Cliffs Stay Blurry",
      body: "Slide 1 showed the plain ReLU network smoothing over the sharp $x = 0.38$ shock. To see why gradient descent stalls there, think of any curve as a recipe of smooth waves, ranging from broad gentle swells (low **wavenumber** $k = 1$) to fine rapid wiggles (high wavenumber $k = 16$). Sharp jumps require strong high-$k$ waves.\n\nDuring training, how fast a wide neural network shrinks error in wave mode $k$ is governed by its **Neural Tangent Kernel (NTK)**, a mathematical operator describing how a weight update at one coordinate nudges predictions elsewhere. Error in mode $k$ decays as $e^{-\\lambda_k t}$, where plain ReLU eigenvalues plunge like $\\lambda_k \\sim 1/k^2$: a sharp $k = 10$ shock feature converges roughly `100` times slower than a broad $k = 1$ slope! Below the curve, the **FFT Error Spectrum** decomposes $\\hat{y}(x) - y_{\\text{true}}(x)$ by wavenumber $k$ on a $\\log_{10}$ scale from $10^{-4}$ (tiny) to $10^0$ (large). Tall orange bars lingering on the right confirm that plain ReLU is specifically stuck on high-$k$ detail. Next, we cure that bottleneck by changing how we represent $x$.",
      callout:
        "Tall orange bars on the right half of the FFT chart prove plain ReLU struggles specifically with fine high-wavenumber features.",
      presetPatch: {
        archView: "relu",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve", "fft"],
      focusHandles: [],
      hudIndices: [0],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-3-rff-preview",
      kicker: "Fourier Features",
      title: "3. Fixing Blurry Cliffs With Random Fourier Features (RFF)",
      body: "Slide 2 revealed that plain ReLU starves high-$k$ waves because its NTK eigenvalues decay as $1/k^2$. **Random Fourier Features (RFF)** cure this spectral bias without changing the network size or optimizer. Before the first hidden layer, we lift each scalar coordinate $x$ into a vector of fixed sine and cosine waves $[\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$. Here $B$ is a fixed table of random base frequencies drawn once, and the **bandwidth** $\\sigma$ controls how fast those input harmonics oscillate.\n\nPresenting coordinates through oscillating waves flattens the NTK learning speed across wavenumbers up to scale $\\sigma$. On screen right now at moderate $\\sigma = 5.5$, the solid blue RFF curve snaps cleanly onto both the $x = 0.38$ shock and the trailing wake ripples. On the FFT chart below, every blue high-$k$ error bar plunges far below orange ReLU. That raises an immediate engineering question for Slide 4: if raising $\\sigma$ helps so much, what breaks if we crank $\\sigma$ too high?",
      callout:
        "At moderate bandwidth $\\sigma = 5.5$, blue RFF resolves both the steep $x = 0.38$ shock and trailing wake ripples with the exact same 24-unit MLP.",
      presetPatch: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve", "fft"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Two Deeper Traps",
      title: "4. Beyond Blurry Shocks: Noise Ringing and Symmetric Geometry",
      body: "Slide 3 showed moderate Fourier bandwidth snapping cleanly onto sharp shocks. Unfortunately, real engineering meshes exported from **CAD** (Computer-Aided Design) carry tiny coordinate measurement or tessellation **jitter** $\\delta$, nudging the gray training dots slightly off the clean curve. Look at the jagged blue curve on screen right now at extreme bandwidth $\\sigma = 16$: instead of stopping at the true shock, the model overfits noise between dots with wild **Runge-Gibbs ringing**. That neural artifact inflates **Sobolev slope error** $\\|\\nabla e\\|$ (average derivative mismatch), ruining derived heat fluxes and wall shear stresses.\n\nIn Steps 1 through 3, you will test ReLU spectral bias, tune RFF bandwidth $\\sigma$, and trigger this noise-ringing trap firsthand. Then Step 4 switches to a 2D **2-vane turbine channel**, revealing a second failure mode where identical local coordinates collide across symmetric walls until global geometry and surface normals restore uniqueness.",
      callout:
        "Extreme $\\sigma = 16$ under CAD jitter $\\delta = 0.07$ causes wild neural ringing between dots, spiking derivative error $\\|\\nabla e\\|$.",
      presetPatch: {
        archView: "both",
        rffSigma: 16.0,
        cadJitter: 0.07,
        trainEpochs: 300,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve", "fft"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
    }
  ],
  defaultParams: {
    archView: "both",
    rffSigma: 5.5,
    cadJitter: 0.0,
    trainEpochs: 240,
    lr: 0.03,
    vaneCamber: 0.12,
    useGeoConditioning: false
  },
  controls: [
    {
      kind: "segment",
      key: "archView",
      label: "MLP Curve View",
      options: [
        { value: "both", label: "Overlay Both" },
        { value: "relu", label: "Plain ReLU" },
        { value: "rff", label: "Fourier RFF" }
      ]
    },
    {
      kind: "slider",
      key: "rffSigma",
      label: "Fourier Scale σ",
      min: 0.5,
      max: 18.0,
      step: 0.5,
      visibleWhen: (p) => getCompareView(p) !== "relu"
    },
    {
      kind: "slider",
      key: "cadJitter",
      label: "CAD Sample Jitter δ",
      min: 0.0,
      max: 0.12,
      step: 0.01,
      visibleWhen: (p) => getCompareView(p) !== "relu"
    },
    {
      kind: "slider",
      key: "trainEpochs",
      label: "Adam Epochs",
      min: 40,
      max: 400,
      step: 20
    },
    {
      kind: "slider",
      key: "vaneCamber",
      label: "2-Vane Camber κ",
      min: 0.04,
      max: 0.18,
      step: 0.01
    },
    {
      kind: "toggle",
      key: "useGeoConditioning",
      label: "Global Geo / Normal Cond.",
      onLabel: "Geo + Normal On",
      offLabel: "Local (x,y,sdf) Only"
    }
  ],
  presets: [
    {
      id: "relu-vs-rff-shock",
      label: "NTK Spectral Bias vs RFF",
      description: "Plain ReLU stalls on shock + wake ripples; moderate σ = 5.5 RFF resolves every mode.",
      params: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.12,
        useGeoConditioning: false
      }
    },
    {
      id: "e003-ringing-trap",
      label: "High-σ + Jitter Ringing Trap",
      description: "Over-tuned σ = 16 with CAD sample jitter δ = 0.07 overfits noise and spikes Sobolev gradient error.",
      params: {
        archView: "both",
        rffSigma: 16.0,
        cadJitter: 0.07,
        trainEpochs: 300,
        vaneCamber: 0.12,
        useGeoConditioning: false
      }
    },
    {
      id: "vane-non-uniqueness-resolved",
      label: "2-Vane Conditioning (GeoTransolver)",
      description: "Toggle global normal/camber conditioning to break identical (x, y, sdf) collapse.",
      params: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.16,
        useGeoConditioning: true
      }
    }
  ],
  steps: [
    {
      id: "ntk-spectral-bias",
      title: "Plain ReLU Spectral Bias on Shocks",
      body: "Before changing architectures, test the simplest engineering question: can extra training time alone fix plain ReLU's blurred shock at $x = 0.38$? Right now the 24-unit coordinate MLP has trained for only `60` Adam epochs. Because a plain ReLU network's Neural Tangent Kernel eigenvalues decay rapidly as $\\lambda_k \\sim k^{-2}$, fine high-wavenumber modes shrink roughly `100` times slower than broad trends.\n\nDrag the vertical purple probe line right across the shock cliff at $x = 0.38$ to inspect live truth versus prediction values. Then extend the **Adam Epochs** training budget far into the long-training regime and watch whether extra gradient steps ever make the orange curve snap crisp across the shock and trailing wake ripples.",
      tryPrompt:
        "Give the plain ReLU network a much longer training budget and inspect the live purple probe at $x = 0.38$ to test whether extra epochs alone sharpen the shock.",
      presetPatch: {
        archView: "relu",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 60,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleControls: ["trainEpochs", "archView"],
      visibleLayers: ["curve"],
      canvasStage: "spectral-curve",
      focusHandles: ["probeX"],
      hudIndices: [0],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt:
          "Run a long training budget on Plain ReLU to verify that spectral bias keeps smoothing the shock even after extensive optimization.",
        hint: "Move the Adam Epochs slider well into the upper half of its range (hundreds of epochs) and watch the orange curve near $x = 0.38$.",
        check: (_sim, params) => Number(params.trainEpochs ?? 60) >= 280,
        progressText: (sim, params) => {
          const r = ensureResult(sim, params);
          return `Epochs: ${Math.round(Number(params.trainEpochs ?? 60))} · High-k MSE: ${r.relu.highKMse.toExponential(1)}`;
        }
      },
      takeaway:
        "Plain ReLU coordinate MLPs suffer strong NTK spectral bias, smoothing over steep shocks even after hundreds of Adam training epochs.",
      whyExplanation:
        "Extending optimization far into the long-training regime exposed why waiting longer is an inefficient fix for blurry PDE surrogates. Because plain ReLU's NTK spectrum starves high-wavenumber eigenvalues at rate $k^{-2}$, gradient descent puts almost all of its early progress into broad slopes while leaving the sharp $x = 0.38$ discontinuity smeared.",
      camera: { scale: 1.12, nx: 0.45, ny: 0.48 },
      formalization: {
        label: "Formalize: NTK Eigenvalue Decay",
        formula: "e^{-\\lambda_k t}, \\qquad \\lambda_k^{\\mathrm{ReLU}} \\sim k^{-2} \\;\\ll\\; \\lambda_k^{\\mathrm{RFF}}",
        note: "Under gradient flow, residual error in wavenumber eigenmode $k$ decays exponentially at rate $\\lambda_k$ determined by the Neural Tangent Kernel.",
        citations: ["tancik2020fourier"]
      }
    },
    {
      id: "random-fourier-features",
      title: "Random Fourier Features & Bandwidth σ",
      bridgePages: [
        {
          id: "bridge-2a-rff-lifting",
          kicker: "Concept Bridge",
          title: "Lifting Coordinates With Random Fourier Features (RFF)",
          body: "In Step 1, giving plain ReLU hundreds of extra training epochs still left the $x = 0.38$ shock blurred. **Random Fourier Features (RFF)** break that bottleneck at the input layer. Instead of feeding raw $x$ into the MLP, we map $x$ through a fixed random frequency matrix $B$ scaled by a single **bandwidth knob** $\\sigma$: $\\gamma(x) = [\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$.\n\nThink of $\\sigma$ as tuning the finest musical pitch available to the network. At low $\\sigma = 1.0$, the input waves are too broad to carve a steep cliff, so the blue RFF curve looks just as blurry as orange ReLU. Below the curve, the **FFT Error Spectrum** plots error magnitude $|\\hat{e}_k|$ across wavenumbers $k = 1$ through $16$ on a $\\log_{10}$ scale, with an interactive $\\sigma$ rail right beneath it. Next, you will widen $\\sigma$ directly and watch the high-$k$ spectrum collapse.",
          callout:
            "Compare blue RFF against orange ReLU on the FFT bars below: when $\\sigma$ is too low, both networks stall on high-$k$ shock modes.",
          presetPatch: {
            archView: "both",
            rffSigma: 1.0,
            cadJitter: 0.0,
            trainEpochs: 240,
            vaneCamber: 0.12,
            useGeoConditioning: false
          },
          visibleLayers: ["curve", "fft"],
          canvasStage: "rff-fft",
          focusHandles: ["sigmaScale"],
          hudIndices: [0, 1, 2],
          autoPlay: false,
          camera: { scale: 1.04, nx: 0.50, ny: 0.52 }
        }
      ],
      body: "Right now both networks start on equal footing: the Fourier bandwidth sits down at $\\sigma = 1.0$, so blue RFF blurs the $x = 0.38$ shock almost as badly as orange ReLU. Raising $\\sigma$ widens the effective bandwidth of the network's Neural Tangent Kernel, letting Adam learn steep jumps and fine wake ripples at nearly the same speed as smooth slopes.\n\nDrag the $\\sigma$ handle along the bottom rail (or use the **Fourier Scale** slider) to widen the Fourier feature bandwidth until the blue curve locks sharply onto both the shock cliff and the trailing wake oscillations, driving blue `RFF Test MSE` and high-$k$ FFT error bars cleanly below plain ReLU.",
      tryPrompt:
        "Widen the Fourier bandwidth along the bottom $\\sigma$ rail until the blue curve snaps sharply onto the shock and wake ripples, crushing the high-$k$ blue FFT bars below orange ReLU.",
      presetPatch: {
        archView: "both",
        rffSigma: 1.0,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleControls: ["rffSigma", "archView"],
      visibleLayers: ["curve", "fft"],
      canvasStage: "rff-fft",
      focusHandles: ["sigmaScale", "probeX"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt:
          "Tune the Fourier bandwidth so RFF sharply resolves the shock and wake, driving clean test error well below plain ReLU across high-wavenumber modes.",
        hint: "Slide the $\\sigma$ handle rightward out of the low-frequency regime into a moderate bandwidth range until the blue curve hugs the shock jump and `RFF Test MSE` drops below `1.5e-2`.",
        check: (sim, params) => {
          const r = ensureResult(sim, params);
          return sim.rffSigma >= 4.0 && r.rff.testMse < 0.015 && r.rff.highKMse < r.relu.highKMse;
        },
        progressText: (sim, params) => {
          const r = ensureResult(sim, params);
          return `σ=${sim.rffSigma.toFixed(1)} · RFF MSE=${r.rff.testMse.toExponential(1)} vs ReLU=${r.relu.testMse.toExponential(1)}`;
        }
      },
      microCheck: {
        question:
          "How do Random Fourier Features $\\gamma(x) = [\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$ overcome Plain ReLU's spectral bias on sharp shocks?",
        options: [
          "They lift 1D coordinates onto higher-frequency trigonometric harmonics, flattening the NTK eigenvalue spectrum up to bandwidth scale $\\sigma$.",
          "They enforce $\\det J = 1$ on every hidden weight matrix during Adam updates.",
          "They replace backpropagation with an exact tridiagonal linear solver.",
          "They low-pass filter the target shock until every discontinuity disappears."
        ],
        correctIndex: 0,
        hint: "Think about how lifting inputs into sine and cosine waves alters the frequency decay of the Neural Tangent Kernel.",
        explanation:
          "Random Fourier embeddings turn the coordinate kernel into a shift-invariant trigonometric kernel whose bandwidth scales directly with $\\sigma$. Flattening the NTK spectrum allows ordinary Adam updates to fit high-wavenumber shock and wake modes rapidly."
      },
      takeaway:
        "Lifting coordinates through Random Fourier Features tunes NTK bandwidth directly via $\\sigma$ so standard MLPs can resolve sharp shocks.",
      whyExplanation:
        "Raising $\\sigma$ widened the shift-invariant Fourier kernel and lifted the high-$k$ NTK eigenvalues so Adam could reduce sharp shock error at nearly the same pace as smooth background slopes. That explains why blue bars dropped across $k \\ge 5$ without adding a single extra hidden neuron.",
      camera: { scale: 1.04, nx: 0.50, ny: 0.54 },
      formalization: {
        label: "Formalize: Shift-Invariant Fourier NTK",
        formula:
          "\\gamma(x) = \\begin{bmatrix}\\cos(2\\pi \\sigma B x) \\\\ \\sin(2\\pi \\sigma B x)\\end{bmatrix}, \\qquad K_\\gamma(x, x') = \\frac{1}{m}\\sum_{j=1}^m \\cos\\!\\big(2\\pi \\sigma b_j (x - x')\\big)",
        note: "This stationary Fourier embedding creates a tunable NTK bandwidth proportional to $\\sigma$, letting coordinate MLPs fit sharp features rapidly.",
        citations: ["tancik2020fourier", "li2021fno"]
      }
    },
    {
      id: "jitter-ringing-trap",
      title: "Over-Tuned Bandwidth: High σ + CAD Sample Jitter",
      bridgePages: [
        {
          id: "bridge-3a-cad-sobolev",
          kicker: "Concept Bridge",
          title: "CAD Sample Jitter, Train-vs-Test Gap & Sobolev Slope Error",
          body: "Step 2 showed that widening $\\sigma$ resolves clean shocks dramatically. So why not set $\\sigma$ as high as possible on every physics dataset? Real industrial meshes imported from **CAD** (Computer-Aided Design) carry slight coordinate or sensor **jitter** $\\delta$, nudging the `64` gray training dots slightly above and below the true curve.\n\nHere we separate two error scores carefully. `Train MSE` measures error on those noisy gray sample dots, whereas `Test MSE` measures error on dense unseen clean truth. When $\\sigma$ is pushed too high, the flexible Fourier basis wiggles wildly between dots to interpolate noise, an overfitting artifact called **Runge-Gibbs ringing**. Even while `Train MSE` keeps falling in the Inspector, clean `Test MSE` reverses higher and **Sobolev slope error** $\\|\\nabla e\\|$ (average derivative mismatch $|d\\hat{y}/dx - dy/dx|$) explodes, wrecking physical quantities like heat flux and wall shear stress.",
          callout:
            "Watch both the Live Inspector and `Slope ||∇e||`: overfitting CAD noise lowers training error while making clean test error and slopes far worse.",
          presetPatch: {
            archView: "both",
            rffSigma: 5.5,
            cadJitter: 0.06,
            trainEpochs: 280,
            vaneCamber: 0.12,
            useGeoConditioning: false
          },
          visibleLayers: ["curve", "fft"],
          canvasStage: "jitter-ringing",
          focusHandles: ["sigmaScale"],
          hudIndices: [1, 2, 3],
          autoPlay: false,
          camera: { scale: 1.06, nx: 0.48, ny: 0.52 }
        }
      ],
      body: "On screen right now, realistic **CAD Sample Jitter** is active, shifting the `64` gray training dots slightly off the dashed black truth. At moderate bandwidth $\\sigma = 5.5$, the blue RFF curve stays well-behaved because its input harmonics are smooth enough to average out point-to-point mesh noise while still tracking the shock.\n\nNow intentionally break that balance to witness the high-bandwidth overfitting trap. Keep CAD jitter active and over-widen the Fourier bandwidth along the bottom $\\sigma$ rail until rapid **Runge-Gibbs ringing** erupts between training dots, clean `Test MSE` rises above `Train MSE`, and `Slope ||∇e||` spikes upward.",
      tryPrompt:
        "Keep CAD sample jitter active and over-widen the Fourier bandwidth until noise ringing erupts between dots and clean test error exceeds training error.",
      presetPatch: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.06,
        trainEpochs: 280,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleControls: ["rffSigma", "cadJitter"],
      visibleLayers: ["curve", "fft"],
      canvasStage: "jitter-ringing",
      focusHandles: ["sigmaScale"],
      hudIndices: [1, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      showInspectorInGuided: true,
      goal: {
        prompt:
          "Under active CAD jitter, over-tune the Fourier bandwidth into the noise-ringing regime where clean Test MSE exceeds noisy Train MSE.",
        hint: "Keep CAD Sample Jitter near its starting noisy level and drag the $\\sigma$ handle far to the right end of the rail until wild blue wiggles trigger the ringing warning.",
        check: (sim, params) => {
          const r = ensureResult(sim, params);
          return (
            sim.rffSigma >= 14 &&
            Number(params.cadJitter ?? 0) >= 0.05 &&
            r.rff.testMse > r.rff.trainMse
          );
        },
        progressText: (sim, params) => {
          const r = ensureResult(sim, params);
          return `σ=${sim.rffSigma.toFixed(1)} · ||∇e||=${r.rff.sobolevGradErr.toFixed(1)} · Test/Train=${(r.rff.testMse / Math.max(1e-6, r.rff.trainMse)).toFixed(2)}×`;
        }
      },
      microCheck: {
        question:
          "When CAD sample jitter $\\delta > 0$ is present, why does cranking Fourier bandwidth $\\sigma$ far above the shock's natural scale degrade physical surrogate accuracy?",
        options: [
          "High-frequency Fourier modes fit point-to-point sample jitter between nodes, worsening unseen Test MSE and exploding Sobolev derivative error $\\|\\nabla e\\|$.",
          "Large $\\sigma$ forces all ReLU activations to zero everywhere on $[0, 1]$.",
          "CAD jitter removes the true pressure discontinuity at $x = 0.38$ from physics.",
          "High $\\sigma$ turns off Adam momentum inside the output layer."
        ],
        correctIndex: 0,
        hint: "Look closely at the wild blue oscillations connecting the noisy gray dots between clean truth points.",
        explanation:
          "Excessively high bandwidth lets the network memorize sample noise between training points. While training loss on those jittered dots drops, wild inter-sample wiggles blow up spatial derivatives and hurt generalization on clean unseen coordinates."
      },
      takeaway:
        "Over-tuned Fourier bandwidth under noisy CAD samples triggers Runge-Gibbs ringing, reversing the train-test gap and spiking derivative error.",
      whyExplanation:
        "Pushing $\\sigma$ into the extreme high-frequency regime under noisy CAD coordinates demonstrated the bias-variance tradeoff in frequency space. Too little bandwidth blurs real shocks, while excessive bandwidth memorizes point jitter and destroys spatial derivatives, which is why practical physics surrogates pair moderate $\\sigma$ with Sobolev derivative regularization or spectral mode truncation.",
      camera: { scale: 1.06, nx: 0.48, ny: 0.52 },
      formalization: {
        label: "Formalize: Sobolev Derivative Regularization",
        formula:
          "\\mathcal{L}_{\\mathrm{Sobolev}}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\Big(\\|\\hat{y}_i - y_i\\|_2^2 + \\lambda_{\\nabla}\\|\\nabla_x \\hat{y}_i - \\nabla_x y_i\\|_2^2\\Big)",
        note: "Penalizing spatial derivative mismatches alongside value errors (or truncating excessive Fourier modes) suppresses inter-sample ringing while keeping true shocks crisp.",
        citations: ["czarnecki2017", "li2021fno"]
      }
    },
    {
      id: "two-vane-non-uniqueness",
      title: "2-Vane Non-Uniqueness vs Geo Conditioning",
      bridgePages: [
        {
          id: "bridge-4a-two-vane-channel",
          kicker: "Concept Bridge 1 of 2",
          title: "Meet the 2-Vane Channel: Pressure Side vs. Suction Side",
          body: "Steps 1 through 3 mastered 1D frequency resolution and noise tradeoffs. Now we move to a 2D fluid passage between two curved turbine blades, controlled by blade bend (**camber** $\\kappa$) and chord position $x_c$ from `0` (leading nose) to `1` (trailing tail). Incoming air enters from left to right. Because the curved passage turns the flow, the upper orange blade wall experiences positive pressure ($C_p > 0$, labeled $P_+$), where **pressure coefficient** $C_p$ measures dimensionless push relative to ambient flow. The lower blue wall experiences negative suction ($C_p < 0$, labeled $P_-$) as air accelerates around its curve.\n\nNotice the vertical dashed line linking one orange dot near the upper wall and one blue dot near the lower wall. A popular local geometric feature is the **signed distance function** $\\mathrm{sdf}$, which records only the shortest scalar distance to the nearest solid wall. Because both dots sit equally close to their walls at the same chord slice, scalar $\\mathrm{sdf}$ alone cannot tell which side of the passage a point belongs to.",
          callout:
            "Upper orange $P_+$ carries positive pressure ($C_p > 0$) while lower blue $P_-$ carries negative suction ($C_p < 0$), yet both share identical local wall distance.",
          presetPatch: {
            archView: "both",
            rffSigma: 5.5,
            cadJitter: 0.0,
            trainEpochs: 240,
            vaneCamber: 0.16,
            useGeoConditioning: false
          },
          visibleLayers: ["vane"],
          focusHandles: ["vaneProbe"],
          hudIndices: [4],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
        },
        {
          id: "bridge-4b-normals-uniqueness",
          kicker: "Concept Bridge 2 of 2",
          title: "Why Local-Only Inputs Collapse and How Surface Normals Fix It",
          body: "Here is why even infinite Fourier bandwidth $\\sigma$ cannot solve the 2-vane channel from local coordinates alone. A deterministic neural network is a mathematical function: if you feed it the exact same input tuple twice, it can return only **one** output number. When opposite faces in a symmetric channel present identical local $(x, y, \\mathrm{sdf})$ features, minimizing squared error forces the MLP to output the compromise average of $P_+$ and $P_-$ for both walls, creating a severe prediction error called **identical-input collapse**.\n\nHow do modern neural CFD architectures like GeoTransolver break this symmetry? They inject **outward surface normals** $\\mathbf{n}_\\Gamma$ (unit arrows pointing perpendicular out of each wall into the fluid, shown in green on screen) together with global geometry tokens describing blade camber and channel orientation. Because the upper and lower walls point in opposite directions, their input vectors immediately become distinct and uniquely separable.",
          callout:
            "Green outward normal arrows $\\mathbf{n}_\\Gamma$ point oppositely from the upper and lower walls, restoring a unique one-to-one mapping.",
          presetPatch: {
            archView: "both",
            rffSigma: 5.5,
            cadJitter: 0.0,
            trainEpochs: 240,
            vaneCamber: 0.16,
            useGeoConditioning: true
          },
          visibleLayers: ["vane"],
          focusHandles: ["vaneProbe"],
          hudIndices: [4],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Right now **Global Geo / Normal Cond.** is turned OFF, so the coordinate MLP sees only local $(x, y, \\mathrm{sdf})$ inputs. Compare the true $C_p$ values against the predicted $\\hat{y}$ readouts on the upper orange pressure wall ($P_+$) and lower blue suction wall ($P_-$): both walls collapse to the exact same averaged prediction, leaving `2-Vane Cp Err` very large.\n\nDrag the chord probe handle $x_c$ from nose to tail (and optionally vary **2-Vane Camber** $\\kappa$) to verify that identical-input collapse persists along the entire blade. Then enable the missing geometric orientation context so outward surface normals $\\mathbf{n}_\\Gamma$ and global camber features break the symmetry and let the model predict both pressure and suction faces accurately.",
      tryPrompt:
        "Inspect the local-only pressure collision along the blade chord, then supply geometric orientation context to separate the pressure and suction faces accurately.",
      presetPatch: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.16,
        useGeoConditioning: false
      },
      visibleControls: ["useGeoConditioning", "vaneCamber"],
      visibleLayers: ["vane"],
      canvasStage: "vane-full",
      focusHandles: ["vaneProbe"],
      hudIndices: [4, 1, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt:
          "Break the 2-vane identical-input collapse by supplying surface-normal and global geometry conditioning so `2-Vane Cp Err` drops nearly to zero.",
        hint: "Toggle Global Geo / Normal Cond. ON to reveal the green outward surface normals $\\mathbf{n}_\\Gamma$ and separate the upper orange and lower blue pressure predictions.",
        check: (sim, params) =>
          Boolean(params.useGeoConditioning) && ensureResult(sim, params).vane.geoMlpError < 0.05,
        progressText: (sim, params) => {
          const v = ensureResult(sim, params).vane;
          const err = params.useGeoConditioning ? v.geoMlpError : v.localMlpError;
          return `${params.useGeoConditioning ? "Geo + Normal ON" : "Local-Only Collapse"} · Cp Err: ${err.toFixed(3)}`;
        }
      },
      takeaway:
        "Identical local $(x, y, \\mathrm{sdf})$ inputs collapse opposite aerodynamic faces into one average unless surface normals and global geometry break symmetry.",
      whyExplanation:
        "Enabling outward surface normals $\\mathbf{n}_\\Gamma$ and global camber conditioning resolved an architectural limitation that no amount of training data or Fourier frequency could fix. Because the upper and lower blade walls face opposite directions into the airflow, adding orientation and global shape tokens turned a many-to-one input collision into a clean one-to-one physical mapping.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Geometry-Conditioned Neural Operators",
        formula:
          "\\hat{C}_p(\\mathbf{x}) = \\Phi_{\\theta}\\!\\big(\\gamma(\\mathbf{x}),\\; \\mathrm{sdf}(\\mathbf{x}),\\; \\mathbf{n}_\\Gamma,\\; \\mathbf{z}_{\\mathrm{global}}\\big) \\;\\not\\equiv\\; \\mathrm{MLP}(x, y, \\mathrm{sdf})",
        note: "Injecting unit surface normals $\\mathbf{n}_\\Gamma$ and global multi-scale geometry tokens $\\mathbf{z}_{\\mathrm{global}}$ restores unique separability across symmetric boundaries.",
        citations: ["geotransolver2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab06-q1-spectral-bias",
      title: "Diagnosing NTK Spectral Bias",
      question:
        "When a plain ReLU coordinate MLP trains on a 1D pressure shock, why does it match the broad background slope quickly while leaving the sharp $x = 0.38$ jump blurred?",
      options: [
        "Gradient descent refuses to update weights on flat regions of the domain.",
        "Its Neural Tangent Kernel eigenvalues decay rapidly with wavenumber $k$ ($\\lambda_k \\sim k^{-2}$), so smooth low-$k$ modes converge orders of magnitude faster than steep high-$k$ jumps.",
        "Plain ReLU networks learn high-frequency noise first and completely ignore low-frequency slopes.",
        "ReLU coordinate networks require periodic boundary conditions before Adam can compute gradients."
      ],
      correctIndex: 1,
      hint: "Compare the heights of the orange FFT error bars at low wavenumber $k = 1$ versus high wavenumber $k = 12$ to $16$.",
      explanation:
        "Under gradient flow, each spectral eigenmode shrinks as $e^{-\\lambda_k t}$. Because a plain ReLU network's NTK eigenvalues drop roughly as $k^{-2}$, smooth low-frequency shapes converge rapidly while steep discontinuities stall.",
      presetPatch: {
        archView: "relu",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve", "fft"],
      hudIndices: [0, 2]
    },
    {
      id: "lab06-q2-sobolev-meaning",
      title: "Role of Sobolev Derivative Error",
      question:
        "Why do computational physics surrogates monitor Sobolev slope error $\\|\\nabla e\\|$ alongside standard pointwise value MSE?",
      options: [
        "Ordinary MSE ignores every training point located near the middle of the domain.",
        "Sobolev error automatically denoises raw CAD meshes without changing the network.",
        "A ringing curve can pass close to noisy sample dots (low value MSE) while having wildly inaccurate slopes that ruin derived heat fluxes and shear stresses.",
        "Sobolev regularization converts curved 2D airfoils into flat 1D plates."
      ],
      correctIndex: 2,
      hint: "Think about high-$\\sigma$ ringing between gray sample dots: value error right at the dots looks tiny, while steep oscillations wreck the derivative.",
      explanation:
        "Engineering outputs such as heat flux, wall shear stress, and fluid velocity depend directly on spatial derivatives of the predicted field. Tracking Sobolev gradient error $\\|\\nabla \\hat{y} - \\nabla y\\|$ catches high-frequency ringing that pointwise MSE misses.",
      presetPatch: {
        archView: "both",
        rffSigma: 16.0,
        cadJitter: 0.07,
        trainEpochs: 280,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve", "fft"],
      hudIndices: [1, 3]
    },
    {
      id: "lab06-q3-optimal-sigma",
      title: "Tuning RFF Bandwidth Under Noise",
      question:
        "You train an RFF surrogate on a CAD mesh with measurable coordinate jitter $\\delta = 0.06$. Which diagnostic signature reveals that your chosen bandwidth $\\sigma$ is too high?",
      options: [
        "Both training MSE and clean test MSE stay flat and identical across the shock.",
        "Plain ReLU starts outperforming RFF strictly at the lowest mode $k = 1$.",
        "Every high-wavenumber FFT error bar falls steadily toward $10^{-6}$.",
        "Noisy Train MSE drops very low while clean Test MSE rises above Train MSE and slope error $\\|\\nabla e\\|$ spikes."
      ],
      correctIndex: 3,
      hint: "Compare clean unseen test error against noisy training error when Runge-Gibbs ringing takes over.",
      explanation:
        "When $\\sigma$ is set too wide for noisy samples, the model interpolates point-to-point jitter. Training MSE falls, yet unseen clean Test MSE reverses higher than Train MSE and derivative error $\\|\\nabla e\\|$ surges.",
      presetPatch: {
        archView: "both",
        rffSigma: 16.0,
        cadJitter: 0.06,
        trainEpochs: 280,
        vaneCamber: 0.12,
        useGeoConditioning: false
      },
      visibleLayers: ["curve", "fft"],
      hudIndices: [1, 2, 3]
    },
    {
      id: "lab06-q4-non-uniqueness",
      title: "Why Higher σ Cannot Fix 2-Vane Collapse",
      question:
        "In the symmetric 2-vane turbine channel, why does raising RFF bandwidth $\\sigma$ from `5.5` to `16` still fail to separate the orange pressure face $P_+$ from the blue suction face $P_-$?",
      options: [
        "Both faces share identical local $(x, y, \\mathrm{sdf})$ input tuples, and no deterministic function can output two distinct pressures for the exact same input.",
        "Fourier features only represent positive pressures and clip negative suction values to zero.",
        "Signed distance $\\mathrm{sdf}$ diverges to infinity near curved airfoil walls.",
        "Increasing camber $\\kappa$ equalizes aerodynamic pressure across both walls."
      ],
      correctIndex: 0,
      hint: "Ask how many distinct outputs a single-valued function $f(\\text{input})$ can return when two targets share the exact same input vector.",
      explanation:
        "Because opposite channel points feed identical local $(x, y, \\mathrm{sdf})$ values into the network, minimizing squared error forces any deterministic function to predict their average regardless of network width or Fourier bandwidth. Adding outward normals $\\mathbf{n}_\\Gamma$ and global shape context makes the inputs distinct.",
      presetPatch: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.16,
        useGeoConditioning: false
      },
      visibleLayers: ["vane"],
      hudIndices: [4]
    },
    {
      id: "lab06-q5-sdf-normal",
      title: "Signed Distance vs Surface Normal",
      question:
        "What crucial physical information does an outward surface normal vector $\\mathbf{n}_\\Gamma$ carry that a scalar signed distance $\\mathrm{sdf}(\\mathbf{x})$ omits?",
      options: [
        "It replaces fluid viscosity inside the Navier-Stokes momentum equation.",
        "It flattens curved turbine blades into straight horizontal plates.",
        "It specifies which direction the solid boundary faces relative to incoming flow, distinguishing windward pressure faces from leeward suction faces.",
        "It cuts the required number of Adam training epochs exactly in half."
      ],
      correctIndex: 2,
      hint: "Compare two points on opposite walls that both sit at the exact same scalar distance from solid metal.",
      explanation:
        "Scalar $\\mathrm{sdf}(\\mathbf{x})$ reports only how far a query point sits from the nearest boundary, throwing away orientation. Supplying the unit outward normal $\\mathbf{n}_\\Gamma$ alongside global geometry tokens lets architectures like GeoTransolver distinguish pressure faces from suction faces cleanly.",
      presetPatch: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.16,
        useGeoConditioning: true
      },
      visibleLayers: ["vane"],
      hudIndices: [4]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-setup",
      slideId: "intro-1-setup",
      title: "Coordinate MLPs, Implicit Neural Fields & Sharp PDE Discontinuities",
      category: "architecture",
      markdown:
        "Coordinate networks (also called implicit neural representations or PINN backbones) map spatial coordinates $\\mathbf{x} \\in \\mathbb{R}^d$ directly to field values like pressure or velocity [@raissi2019pinn; @tancik2020fourier]. While mesh-free evaluation is attractive for complex geometries, standard ReLU MLPs exhibit a strong inductive bias toward low-frequency piecewise-linear functions, smearing compressible shocks and thin boundary layers unless their input representation is enriched.",
      formula:
        "\\hat{y}_\\theta(x) = W_L\\,\\phi\\big(\\dots \\phi(W_1 x + b_1) \\dots\\big) + b_L, \\qquad \\mathcal{L}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\big(\\hat{y}_\\theta(x_i) - y_i\\big)^2",
      citations: ["raissi2019pinn", "tancik2020fourier"]
    },
    {
      id: "dd-intro-2-spectral-bias",
      slideId: "intro-2-spectral-bias",
      title: "Neural Tangent Kernel Spectral Decay in Plain ReLU MLPs",
      category: "theory",
      markdown:
        "In the wide-network limit, gradient flow on squared loss evolves the residual vector $\\mathbf{e}(t) = \\hat{\\mathbf{y}}(t) - \\mathbf{y}$ linearly under the Neural Tangent Kernel $K(x, x') = \\nabla_\\theta f(x)^\\top \\nabla_\\theta f(x')$ [@tancik2020fourier]. Decomposing $\\mathbf{e}(0)$ into kernel eigenfunctions shows mode $k$ decays as $e^{-\\lambda_k t}$. For ReLU MLPs on raw 1D coordinates, the dot-product kernel is non-stationary and its eigenvalues decay polynomially as $\\lambda_k \\sim k^{-2}$, explaining why high-$k$ shock harmonics lag by orders of magnitude.",
      formula:
        "\\frac{d\\mathbf{e}}{dt} = -K\\,\\mathbf{e} \\implies \\hat{e}_k(t) = e^{-\\lambda_k t}\\,\\hat{e}_k(0), \\qquad \\lambda_k^{\\text{ReLU}} \\sim k^{-2}",
      citations: ["tancik2020fourier"]
    },
    {
      id: "dd-intro-3-rff-preview",
      slideId: "intro-3-rff-preview",
      title: "Bochner's Theorem and Stationary Random Fourier Kernels",
      category: "theory",
      markdown:
        "By Bochner's theorem, any continuous shift-invariant kernel $K(x - x')$ is the Fourier transform of a non-negative frequency distribution [@tancik2020fourier]. Sampling frequencies $b_j \\sim \\mathcal{N}(0, 1)$ and lifting $x$ via $\\gamma(x) = [\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$ induces a stationary Gaussian-like NTK whose spectral width scales linearly with $\\sigma$. Tuning $\\sigma$ directly matches the network's fast-learning frequency passband to the shock and wake spectrum.",
      formula:
        "\\gamma(x) = \\frac{1}{\\sqrt{m}}\\begin{bmatrix}\\cos(2\\pi \\sigma B x) \\\\ \\sin(2\\pi \\sigma B x)\\end{bmatrix}, \\qquad \\mathbb{E}_B[\\gamma(x)^\\top \\gamma(x')] = e^{-2\\pi^2 \\sigma^2 (x - x')^2}",
      citations: ["tancik2020fourier"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Frequency Overfitting vs. Geometric Identifiability in Neural CFD",
      category: "systems",
      markdown:
        "Real-world physics surrogates fail in two distinct ways that require different fixes [@czarnecki2017; @geotransolver2025]. First, excessive spectral capacity under noisy CAD point clouds causes high-frequency overfitting that degrades spatial derivatives and fluxes. Second, even a perfectly regularized local MLP fails when distinct aerodynamic regions share identical local features, motivating global geometry conditioning and multi-scale attention.",
      formula:
        "\\text{Error} = \\underbrace{\\text{Spectral Bias}}_{\\text{too low } \\sigma} + \\underbrace{\\text{Jitter Ringing}}_{\\text{too high } \\sigma,\\; \\delta > 0} + \\underbrace{\\text{Input Non-Uniqueness}}_{\\text{missing } \\mathbf{n}_\\Gamma, \\mathbf{z}_{\\text{global}}}",
      citations: ["czarnecki2017", "geotransolver2025"]
    },
    {
      id: "dd-step-1-ntk-spectral-bias",
      slideId: "ntk-spectral-bias",
      title: "Condition Number of the ReLU Gram Matrix Across Wavenumbers",
      category: "theory",
      markdown:
        "Because the ratio between the largest and $k$-th NTK eigenvalue grows like $\\lambda_1 / \\lambda_k \\sim k^2$, resolving a $k = 16$ wake feature with plain ReLU requires roughly `256` times more gradient steps than fitting the $k = 1$ mean tilt [@tancik2020fourier]. Adaptive optimizers like Adam rescale per-parameter step sizes, yet the ill-conditioned input Gram matrix still strongly favors smooth global modes over localized discontinuities.",
      formula:
        "\\kappa_K(k_{\\max}) = \\frac{\\lambda_1}{\\lambda_{k_{\\max}}} \\sim k_{\\max}^2 \\implies t_{\\text{conv}}(k) \\propto k^2",
      citations: ["tancik2020fourier"]
    },
    {
      id: "dd-bridge-2a-rff-lifting",
      slideId: "bridge-2a-rff-lifting",
      title: "Fourier Feature Lifting vs. Fourier Neural Operators (FNO)",
      category: "architecture",
      markdown:
        "Random Fourier Features act pointwise on coordinates to tune a coordinate MLP's NTK spectrum [@tancik2020fourier], whereas a **Fourier Neural Operator (FNO)** transforms an entire grid field via FFT, multiplies low-to-mid frequency modes by learned weights $R_k$, and transforms back [@li2021fno]. Both methods exploit frequency-domain representations to conquer spectral bias, with RFF serving arbitrary unstructured point queries and FNO excelling on regular grids.",
      formula:
        "(\\mathcal{K}v)(x) = \\mathcal{F}^{-1}\\!\\Big(R_\\phi \\cdot (\\mathcal{F}v)\\Big)(x), \\qquad |k| \\le k_{\\max}",
      citations: ["tancik2020fourier", "li2021fno"]
    },
    {
      id: "dd-step-2-random-fourier-features",
      slideId: "random-fourier-features",
      title: "Tuning RFF Bandwidth σ to Match Target Spectral Energy",
      category: "theory",
      markdown:
        "Choosing $\\sigma$ acts as an explicit spectral prior [@tancik2020fourier]. If $\\sigma$ is far below the highest active wavenumber of the PDE solution, the Gaussian kernel cuts off shock energy before training begins. Once $\\sigma$ matches the signal bandwidth (around `4` to `8` on this 1D shock-wake profile), the empirical NTK spectrum flattens across $k = 1..16$, dropping both test MSE and high-$k$ spectral error by over an order of magnitude.",
      formula:
        "K_\\gamma(x, x') = \\frac{1}{m}\\sum_{j=1}^m \\cos\\!\\big(2\\pi \\sigma b_j (x - x')\\big), \\qquad \\hat{K}_\\gamma(k) \\propto \\exp\\!\\left(-\\frac{k^2}{2\\sigma^2}\\right)",
      citations: ["tancik2020fourier", "li2021fno"]
    },
    {
      id: "dd-bridge-3a-cad-sobolev",
      slideId: "bridge-3a-cad-sobolev",
      title: "Why Derivative Errors Matter More Than Value MSE in Physics",
      category: "systems",
      markdown:
        "In fluid and thermal engineering, designers rarely care only about raw scalar field values: Fourier's law sets heat flux $q = -k\\,\\nabla T$, Newton's viscosity law sets wall shear stress $\\tau_w = \\mu\\,\\partial u / \\partial n$, and momentum balance relies on pressure gradients $\\nabla p$ [@anderson2010; @czarnecki2017]. A small $O(\\epsilon)$ ripple at frequency $k$ amplifies derivative error by factor $k\\epsilon$, making Sobolev norms essential for auditing surrogate fidelity.",
      formula:
        "\\|e\\|_{H^1}^2 = \\int_0^1 \\Big(|e(x)|^2 + |\\nabla_x e(x)|^2\\Big)\\,dx = \\sum_k (1 + 4\\pi^2 k^2)|\\hat{e}_k|^2",
      citations: ["anderson2010", "czarnecki2017"]
    },
    {
      id: "dd-step-3-jitter-ringing-trap",
      slideId: "jitter-ringing-trap",
      title: "Sobolev Regularization & Mode Truncation Against Jitter Ringing",
      category: "architecture",
      markdown:
        "When high-$\\sigma$ Fourier features meet sample jitter $\\delta > 0$, unconstrained MLPs memorize inter-sample noise and suffer a classic generalization gap reversal ($\\text{MSE}_{\\text{test}} > \\text{MSE}_{\\text{train}}$). **Sobolev training** [@czarnecki2017] adds explicit gradient supervision $\\lambda_\\nabla \\|\\nabla_x \\hat{y} - \\nabla_x y\\|_2^2$, while FNO truncates modes above $k_{\\max}$ [@li2021fno], cutting off noise frequencies while preserving legitimate shocks.",
      formula:
        "\\mathcal{L}_{\\mathrm{Sobolev}}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\Big(\\|\\hat{y}_i - y_i\\|_2^2 + \\lambda_{\\nabla}\\|\\nabla_x \\hat{y}_i - \\nabla_x y_i\\|_2^2\\Big)",
      citations: ["czarnecki2017", "li2021fno"]
    },
    {
      id: "dd-bridge-4a-two-vane-channel",
      slideId: "bridge-4a-two-vane-channel",
      title: "Aerodynamic Loading Across Pressure and Suction Sides of a Turbine Vane",
      category: "theory",
      markdown:
        "In a curved turbomachinery cascade, turning the incoming fluid requires a cross-channel pressure gradient balancing centripetal acceleration $\\partial p / \\partial n = \\rho V^2 / R_c$ [@dixon2014turbo; @anderson2010]. Consequently, the concave pressure wall develops higher static pressure ($C_p > 0$) while the convex suction wall accelerates the flow to lower static pressure ($C_p < 0$). That opposite-sign blade loading produces the net aerodynamic lift and shaft torque.",
      formula:
        "C_p(\\mathbf{x}) = \\frac{p(\\mathbf{x}) - p_\\infty}{\\frac{1}{2}\\rho_\\infty U_\\infty^2}, \\qquad \\frac{\\partial p}{\\partial n} = \\frac{\\rho V^2}{R_c}",
      citations: ["dixon2014turbo", "anderson2010"]
    },
    {
      id: "dd-bridge-4b-normals-uniqueness",
      slideId: "bridge-4b-normals-uniqueness",
      title: "Conditional Expectation Collapse Under Many-to-One Input Mappings",
      category: "theory",
      markdown:
        "Under squared-error loss, the Bayes-optimal predictor given local feature vector $\\mathbf{z} = (x, y, \\mathrm{sdf})$ is the conditional mean $\\mathbb{E}[C_p \\mid \\mathbf{z}]$ [@geotransolver2025]. Whenever two opposite faces map to the exact same $\\mathbf{z}$, the unique minimizer averages $C_p(P_+)$ and $C_p(P_-)$, leaving irreducible bias $\\mathrm{Var}(C_p \\mid \\mathbf{z}) > 0$ regardless of network depth, width, or Fourier scale. Appending outward surface normals $\\mathbf{n}_\\Gamma$ separates the conditioning sets cleanly.",
      formula:
        "f^*(\\mathbf{z}) = \\mathbb{E}[C_p \\mid \\mathbf{z}] = \\frac{C_p(P_+) + C_p(P_-)}{2}, \\qquad \\text{Bayes Risk} = \\mathrm{Var}(C_p \\mid \\mathbf{z}) > 0",
      citations: ["geotransolver2025"]
    },
    {
      id: "dd-step-4-two-vane-non-uniqueness",
      slideId: "two-vane-non-uniqueness",
      title: "Physics-Attention and Global Geometry Conditioning in GeoTransolver",
      category: "systems",
      markdown:
        "In full 3D external aerodynamics and multi-blade cascades, local coordinates and unsigned or signed wall distances collide frequently across symmetric wings, thin trailing edges, and adjacent vanes [@wu2024transolver; @geotransolver2025]. **GeoTransolver** combines local surface normals $\\mathbf{n}_\\Gamma$ with global multi-scale geometry tokens $\\mathbf{z}_{\\mathrm{global}}$ broadcast into learned physics-attention slices, giving every mesh node full awareness of flow direction and global body shape.",
      formula:
        "\\hat{C}_p(\\mathbf{x}) = \\Phi_{\\theta}\\!\\big(\\gamma(\\mathbf{x}),\\; \\mathrm{sdf}(\\mathbf{x}),\\; \\mathbf{n}_\\Gamma,\\; \\mathbf{z}_{\\mathrm{global}}\\big)",
      citations: ["wu2024transolver", "geotransolver2025"]
    }
  ],
  initSim(params) {
    const sim: Lab06Sim = {
      probeX: 0.38,
      rffSigma: clamp(Number(params.rffSigma ?? 5.5), 0.5, 18),
      vaneProbeX: 0.5,
      lastParamSigma: clamp(Number(params.rffSigma ?? 5.5), 0.5, 18),
      res: null as unknown as SpectralMlpResult,
      lastKey: "",
      activeLayers: { curve: true, fft: true, vane: true }
    };
    ensureResult(sim, params);
    return sim;
  },
  resetSim(sim, params) {
    sim.probeX = 0.38;
    sim.rffSigma = clamp(Number(params.rffSigma ?? 5.5), 0.5, 18);
    sim.vaneProbeX = 0.5;
    sim.lastParamSigma = sim.rffSigma;
    sim.lastKey = "";
    ensureResult(sim, params);
  },
  getHud(sim, params) {
    const res = ensureResult(sim, params);
    const useGeo = Boolean(params.useGeoConditioning ?? false);
    const testRatio = res.rff.testMse / Math.max(1e-6, res.rff.trainMse);
    const ringing = Number(params.cadJitter ?? 0) > 0.015 && sim.rffSigma > 11 && testRatio > 1.5;
    return [
      {
        label: "ReLU Test MSE",
        value: res.relu.testMse.toExponential(2),
        tone: "orange"
      },
      {
        label: "RFF Test MSE",
        value: res.rff.testMse.toExponential(2),
        tone: ringing ? "red" : res.rff.testMse < res.relu.testMse ? "green" : "blue"
      },
      {
        label: "High-k MSE",
        value: `${res.rff.highKMse.toExponential(1)} vs ${res.relu.highKMse.toExponential(1)}`,
        tone: res.rff.highKMse < res.relu.highKMse ? "green" : "amber"
      },
      {
        label: "Slope ||∇e||",
        value: res.rff.sobolevGradErr.toFixed(2),
        tone: ringing ? "red" : "purple"
      },
      {
        label: "2-Vane Cp Err",
        value: (useGeo ? res.vane.geoMlpError : res.vane.localMlpError).toFixed(3),
        tone: useGeo ? "green" : "red"
      }
    ];
  },
  getHandles: buildHandles,
  onDrag(handleId, ctx: PointerCtx, sim) {
    const view = getCompareView(ctx.params);
    const topLegendRows = view === "both" && ctx.safe.w < 460 ? 2 : 1;
    const layout = computeLayout(ctx.safe, sim.activeLayers, topLegendRows);
    if (handleId === "probeX") {
      sim.probeX = clamp((ctx.x - layout.topPlot.x) / layout.topPlot.w, 0.04, 0.96);
    } else if (handleId === "sigmaScale") {
      const t = clamp((ctx.x - layout.sigmaRail.x) / layout.sigmaRail.w, 0, 1);
      sim.rffSigma = Math.round((0.5 + t * 17.5) * 2) / 2;
    } else if (handleId === "vaneProbe") {
      sim.vaneProbeX = clamp((ctx.x - layout.vanePlot.x) / layout.vanePlot.w, 0.16, 0.84);
    }
    ensureResult(sim, ctx.params);
  },
  draw(ctx, safe, state) {
    const res = ensureResult(state.sim, state.params);
    const view = getCompareView(state.params);
    const cadJitter = Number(state.params.cadJitter ?? 0);
    const useGeo = Boolean(state.params.useGeoConditioning ?? false);
    const layers = getLayerFlags(state);
    state.sim.activeLayers = layers;
    const topLegendRows = view === "both" && safe.w < 460 ? 2 : 1;
    const layout = computeLayout(safe, layers, topLegendRows);

    // 1. Top / Full Panel: 1D Shock + Wake Fitting
    if (layers.curve) {
      drawPanelFrame(
        ctx,
        layout.topFrame.x,
        layout.topFrame.y,
        layout.topFrame.w,
        layout.topFrame.h,
        view === "relu"
          ? "Plain ReLU MLP: Shock & Wake (N=64 Adam)"
          : safe.w < 460
          ? "24-Unit MLP: ReLU vs Fourier RFF"
          : "Live 24-Unit Coordinate MLP: Boundary-Layer Shock & Wake Fitting (N=64 Adam)",
        view === "relu"
          ? `Epochs=${Math.round(Number(state.params.trainEpochs ?? 240))} · ReLU MSE=${res.relu.testMse.toExponential(1)}`
          : `σ=${state.sim.rffSigma.toFixed(1)} · δ=${cadJitter.toFixed(2)} · RFF/ReLU=${(res.rff.testMse / Math.max(1e-7, res.relu.testMse)).toFixed(2)}×`,
        PALETTE.blue
      );

      const tp = layout.topPlot;
      const outerTopY = tp.legendY - 2;
      const outerTopH = tp.y + tp.h - outerTopY;
      drawRoundedBox(ctx, tp.x, outerTopY, tp.w, outerTopH, 8, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      ctx.save();
      ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const yTick of [-1, 0, 1]) {
        ctx.fillText(yTick.toFixed(0), tp.x - 5, mapTopY(tp, yTick));
      }
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const xTick of [0, 0.25, 0.5, 0.75, 1.0]) {
        ctx.fillText(xTick.toFixed(2), mapTopX(tp, xTick), tp.y + tp.h + 3);
      }

      ctx.beginPath();
      ctx.rect(tp.x, tp.y, tp.w, tp.h);
      ctx.clip();

      const y0 = mapTopY(tp, 0);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(tp.x, y0);
      ctx.lineTo(tp.x + tp.w, y0);
      ctx.stroke();
      ctx.setLineDash([]);

      // Shock & wake annotations when full-width
      if (!layers.fft && !layers.vane) {
        const shockX = mapTopX(tp, 0.38);
        ctx.strokeStyle = "rgba(235, 104, 52, 0.28)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(shockX, tp.y + 8);
        ctx.lineTo(shockX, tp.y + tp.h - 10);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      if (cadJitter > 0.002) {
        ctx.fillStyle = "rgba(100, 116, 139, 0.5)";
        for (let i = 0; i < res.relu.xTrain.length; i++) {
          ctx.beginPath();
          ctx.arc(
            mapTopX(tp, res.relu.xTrain[i]),
            mapTopY(tp, res.relu.yTrain[i]),
            2.2,
            0,
            Math.PI * 2
          );
          ctx.fill();
        }
      }

      const drawDense = (xs: number[], ys: number[], col: string, lw: number, dash?: number[]) => {
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        for (let i = 0; i < xs.length; i++) {
          const px = mapTopX(tp, xs[i]);
          const py = mapTopY(tp, ys[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      };

      drawDense(res.rff.xDense, res.rff.yTrueDense, PALETTE.ink, 2.0, [5, 4]);
      if (view === "both" || view === "relu") {
        drawDense(res.relu.xDense, res.relu.yPredDense, PALETTE.orange, 2.4);
      }
      if (view === "both" || view === "rff") {
        drawDense(res.rff.xDense, res.rff.yPredDense, PALETTE.blue, 2.6);
      }

      const probePx = mapTopX(tp, state.sim.probeX);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(probePx, tp.y);
      ctx.lineTo(probePx, tp.y + tp.h);
      ctx.stroke();
      ctx.restore();

      // Live (x, y_true, y_hat) readout next to probeX
      if (isHandleFocused(state, "probeX")) {
        const sampleDense = (xs: number[], ys: number[], qx: number) => {
          const idx = clamp(Math.round(qx * (xs.length - 1)), 0, xs.length - 1);
          return ys[idx];
        };
        const yTrueP = targetShockFunction(state.sim.probeX);
        const yReluP = sampleDense(res.relu.xDense, res.relu.yPredDense, state.sim.probeX);
        const yRffP = sampleDense(res.rff.xDense, res.rff.yPredDense, state.sim.probeX);
        const probeText =
          view === "relu"
            ? `x=${state.sim.probeX.toFixed(2)} y=${yTrueP.toFixed(2)} ŷ=${yReluP.toFixed(2)}`
            : view === "rff"
            ? `x=${state.sim.probeX.toFixed(2)} y=${yTrueP.toFixed(2)} ŷ=${yRffP.toFixed(2)}`
            : tp.w < 300
            ? `y=${yTrueP.toFixed(2)} ReLU=${yReluP.toFixed(2)} RFF=${yRffP.toFixed(2)}`
            : `x=${state.sim.probeX.toFixed(2)} · y=${yTrueP.toFixed(2)} · ReLU=${yReluP.toFixed(2)} · RFF=${yRffP.toFixed(2)}`;
        const placeLeft = probePx > tp.x + tp.w * 0.55;
        drawPillLabel(
          ctx,
          probeText,
          placeLeft ? probePx - 8 : probePx + 8,
          tp.y + tp.h - 13,
          {
            align: placeLeft ? "right" : "left",
            color: PALETTE.purple,
            border: `${PALETTE.purple}66`,
            font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
            maxWidth: Math.max(96, tp.w - 10),
            bounds: { x: tp.x, y: tp.y, w: tp.w, h: tp.h }
          }
        );
      }

      // Reserved-band legend pills via drawPillRow (never collide on tp.w < 320)
      const curvePills: { text: string; color?: string; border?: string }[] = [
        { text: tp.w < 320 ? "── Exact" : "── Exact Shock+Wake", color: PALETTE.ink }
      ];
      if (view === "relu" || view === "both") {
        curvePills.push({
          text: tp.w < 320 ? "── ReLU" : "── Plain ReLU",
          color: PALETTE.orange,
          border: PALETTE.orange + "66"
        });
      }
      if (view !== "relu") {
        curvePills.push({
          text: `── RFF σ=${state.sim.rffSigma.toFixed(1)}`,
          color: PALETTE.blue,
          border: PALETTE.blue + "66"
        });
      }
      drawPillRow(ctx, curvePills, tp.x + 4, tp.legendY, Math.max(60, tp.w - 8), {
        align: "right",
        rowH: 18,
        font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace'
      });
    }

    // 2. FFT Wavenumber Error Spectrum + Sigma Rail
    if (layers.fft) {
      const testRatio = res.rff.testMse / Math.max(1e-6, res.rff.trainMse);
      const ringing = view !== "relu" && cadJitter > 0.015 && state.sim.rffSigma > 11 && testRatio > 1.5;

      drawPanelFrame(
        ctx,
        layout.botLeftFrame.x,
        layout.botLeftFrame.y,
        layout.botLeftFrame.w,
        layout.botLeftFrame.h,
        "FFT Error Spectrum |ê_k| (k = 1..16)",
        ringing
          ? `Jitter Ringing! ||∇e||=${res.rff.sobolevGradErr.toFixed(1)}`
          : view === "relu"
          ? "Plain ReLU (Orange)"
          : view === "rff"
          ? "RFF (Blue)"
          : "ReLU (Orange) vs RFF (Blue)",
        ringing ? PALETTE.red : PALETTE.orange
      );
      const fp = layout.fftPlot;
      drawRoundedBox(ctx, fp.x, fp.y, fp.w, fp.h, 6, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      const nBars = 16;
      const gW = fp.w / nBars;
      const bW = Math.max(2.5, gW * 0.34);
      const logBot = -4.0;
      const logTop = 0.0;
      const barH = (v: number) => {
        const lv = Math.log10(Math.max(1e-4, v));
        return clamp((lv - logBot) / (logTop - logBot), 0.02, 1) * (fp.h - 4);
      };

      ctx.save();
      ctx.beginPath();
      ctx.rect(fp.x, fp.y, fp.w, fp.h);
      ctx.clip();
      for (let k = 0; k < nBars; k++) {
        const gx = fp.x + k * gW + gW * 0.14;
        if (view !== "rff") {
          const hRelu = barH(res.relu.errSpectrum[k]);
          ctx.fillStyle = PALETTE.orange;
          ctx.fillRect(gx, fp.y + fp.h - hRelu, bW, hRelu);
        }
        if (view !== "relu") {
          const hRff = barH(res.rff.errSpectrum[k]);
          ctx.fillStyle = PALETTE.blue;
          ctx.fillRect(gx + bW + 1.2, fp.y + fp.h - hRff, bW, hRff);
        }
      }
      ctx.restore();

      ctx.save();
      ctx.font = '500 8px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("10⁰", fp.x - 3, fp.y + 7);
      ctx.fillText("10⁻⁴", fp.x - 3, fp.y + fp.h - 3);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const kt of [1, 4, 8, 12, 16]) {
        ctx.fillText(`k=${kt}`, fp.x + (kt - 0.5) * gW, fp.y + fp.h + 3);
      }

      // Sigma interactive rail
      const sr = layout.sigmaRail;
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("σ", sr.x - 8, sr.y);
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(sr.x, sr.y);
      ctx.lineTo(sr.x + sr.w, sr.y);
      ctx.stroke();
      ctx.restore();
    }

    // 3. 2-Vane Camber Non-Uniqueness (Full-width in Step 4, Bottom-Right in Sandbox)
    if (layers.vane) {
      const vane = res.vane;
      const isFullVane = !layers.curve && !layers.fft;
      drawPanelFrame(
        ctx,
        layout.botRightFrame.x,
        layout.botRightFrame.y,
        layout.botRightFrame.w,
        layout.botRightFrame.h,
        isFullVane
          ? "2-Vane Channel Non-Uniqueness: Identical (x, y, sdf) vs Geo Conditioning"
          : "2-Vane Non-Uniqueness: Local vs Geo",
        useGeo ? "Geo + Normal Cond. ON" : "Local (x, y, sdf) Collapse",
        useGeo ? PALETTE.green : PALETTE.red
      );
      const vp = layout.vanePlot;
      drawRoundedBox(ctx, vp.x, vp.y, vp.w, vp.h, 8, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      ctx.save();
      ctx.beginPath();
      ctx.rect(vp.x, vp.y, vp.w, vp.h);
      ctx.clip();

      // Incoming flow arrows (left -> right through channel)
      for (const fy of [-0.05, 0.0, 0.05]) {
        const ax0 = vp.x + 8;
        const ax1 = vp.x + Math.min(34, vp.w * 0.11);
        const ay = mapVaneY(vp, fy);
        drawArrow(ctx, ax0, ay, ax1, ay, {
          color: "rgba(42, 120, 214, 0.45)",
          lineWidth: 1.4,
          headLen: 4.5
        });
      }
      if (vp.w > 220) {
        ctx.font = '600 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.blue;
        ctx.textAlign = "left";
        ctx.fillText("Flow →", vp.x + 8, mapVaneY(vp, 0.095));
      }

      const drawAirfoil = (
        upper: { x: number; y: number }[],
        lower: { x: number; y: number }[],
        fillCol: string,
        strokeCol: string
      ) => {
        ctx.beginPath();
        upper.forEach((p, idx) => {
          const px = mapVaneX(vp, p.x);
          const py = mapVaneY(vp, p.y);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        for (let i = lower.length - 1; i >= 0; i--) {
          ctx.lineTo(mapVaneX(vp, lower[i].x), mapVaneY(vp, lower[i].y));
        }
        ctx.closePath();
        ctx.fillStyle = fillCol;
        ctx.fill();
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      };

      drawAirfoil(
        vane.upperVaneUpper,
        vane.upperVaneLower,
        "rgba(235, 104, 52, 0.18)",
        PALETTE.orange
      );
      drawAirfoil(
        vane.lowerVaneUpper,
        vane.lowerVaneLower,
        "rgba(42, 120, 214, 0.18)",
        PALETTE.blue
      );

      const sampleWallY = (pts: { x: number; y: number }[], qx: number) => {
        const t = clamp(qx, 0, 1) * (pts.length - 1);
        const i0 = Math.floor(t);
        const i1 = Math.min(pts.length - 1, i0 + 1);
        return pts[i0].y + (t - i0) * (pts[i1].y - pts[i0].y);
      };
      const yPlus = sampleWallY(vane.upperVaneLower, vane.probeX) - vane.sharedLocalSdf;
      const yMinus = sampleWallY(vane.lowerVaneUpper, vane.probeX) + vane.sharedLocalSdf;
      const pPlus = { x: mapVaneX(vp, vane.probeX), y: mapVaneY(vp, yPlus) };
      const pMinus = { x: mapVaneX(vp, vane.probeX), y: mapVaneY(vp, yMinus) };
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(pPlus.x, pPlus.y);
      ctx.lineTo(pMinus.x, pMinus.y);
      ctx.stroke();
      ctx.setLineDash([]);

      // Outward surface normal vectors n_Γ when Geo Conditioning is ON
      if (useGeo) {
        const idxN = clamp(Math.round(vane.probeX * (vane.upperVaneLower.length - 1)), 1, vane.upperVaneLower.length - 2);
        const uPrev = vane.upperVaneLower[idxN - 1];
        const uNext = vane.upperVaneLower[idxN + 1];
        const utx = (uNext.x - uPrev.x) * vp.w;
        const uty = -(uNext.y - uPrev.y) * (vp.h / (vp.yMax - vp.yMin));
        const uLen = Math.max(1e-6, Math.hypot(utx, uty));
        // Outward normal from upper vane lower wall points downward into channel
        let unx = -uty / uLen;
        let uny = utx / uLen;
        if (uny < 0) {
          unx = -unx;
          uny = -uny;
        }
        const upPt = vane.upperVaneLower[idxN];
        const upPx = { x: mapVaneX(vp, upPt.x), y: mapVaneY(vp, upPt.y) };
        const nArrowLen = clamp(vp.h * 0.14, 16, 28);
        drawArrow(ctx, upPx.x, upPx.y, upPx.x + unx * nArrowLen, upPx.y + uny * nArrowLen, {
          color: PALETTE.green,
          lineWidth: 2.0,
          headLen: 5.5
        });

        const lPrev = vane.lowerVaneUpper[idxN - 1];
        const lNext = vane.lowerVaneUpper[idxN + 1];
        const ltx = (lNext.x - lPrev.x) * vp.w;
        const lty = -(lNext.y - lPrev.y) * (vp.h / (vp.yMax - vp.yMin));
        const lLen = Math.max(1e-6, Math.hypot(ltx, lty));
        // Outward normal from lower vane upper wall points upward into channel
        let lnx = lytSign(lty, ltx).nx;
        let lny = lytSign(lty, ltx).ny;
        function lytSign(dy: number, dx: number) {
          let nx = -dy / lLen;
          let ny = dx / lLen;
          if (ny > 0) {
            nx = -nx;
            ny = -ny;
          }
          return { nx, ny };
        }
        const loPt = vane.lowerVaneUpper[idxN];
        const loPx = { x: mapVaneX(vp, loPt.x), y: mapVaneY(vp, loPt.y) };
        drawArrow(ctx, loPx.x, loPx.y, loPx.x + lnx * nArrowLen, loPx.y + lny * nArrowLen, {
          color: PALETTE.green,
          lineWidth: 2.0,
          headLen: 5.5
        });

        ctx.font = '700 9px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.green;
        ctx.textAlign = "left";
        const nOffsetX = Math.abs(state.sim.vaneProbeX - 0.5) < 0.1 ? 20 : 4;
        ctx.fillText("n_Γ", upPx.x + unx * nArrowLen + nOffsetX, upPx.y + uny * nArrowLen);
        ctx.fillText("n_Γ", loPx.x + lnx * nArrowLen + nOffsetX, loPx.y + lny * nArrowLen);
      }

      ctx.fillStyle = PALETTE.orange;
      ctx.beginPath();
      ctx.arc(pPlus.x, pPlus.y, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = PALETTE.blue;
      ctx.beginPath();
      ctx.arc(pMinus.x, pMinus.y, 4.8, 0, Math.PI * 2);
      ctx.fill();

      if (isFullVane) {
        const predP = useGeo ? vane.cpGeoPressurePred : vane.cpMlpLocalOnly;
        const predS = useGeo ? vane.cpGeoSuctionPred : vane.cpMlpLocalOnly;
        const pillBounds = { x: vp.x, y: vp.y, w: vp.w, h: vp.h };
        const placeLeft = pPlus.x > vp.x + vp.w * 0.56;
        const labelX = placeLeft ? pPlus.x - 12 : pPlus.x + 12;
        const align: CanvasTextAlign = placeLeft ? "right" : "left";
        drawPillLabel(
          ctx,
          vp.w < 340
            ? `P₊ +${vane.cpPressureTrue.toFixed(2)} · ŷ=${predP >= 0 ? "+" : ""}${predP.toFixed(2)}`
            : `P₊ Pressure: True +${vane.cpPressureTrue.toFixed(2)} · Pred ${predP >= 0 ? "+" : ""}${predP.toFixed(2)}`,
          labelX,
          Math.max(vp.y + 14, pPlus.y - 16),
          {
            align,
            color: PALETTE.orange,
            border: `${PALETTE.orange}66`,
            maxWidth: Math.max(110, vp.w - 12),
            bounds: pillBounds
          }
        );
        drawPillLabel(
          ctx,
          vp.w < 340
            ? `P₋ ${vane.cpSuctionTrue.toFixed(2)} · ŷ=${predS >= 0 ? "+" : ""}${predS.toFixed(2)}`
            : `P₋ Suction: True ${vane.cpSuctionTrue.toFixed(2)} · Pred ${predS >= 0 ? "+" : ""}${predS.toFixed(2)}`,
          labelX,
          Math.min(vp.y + vp.h - 14, pMinus.y + 18),
          {
            align,
            color: PALETTE.blue,
            border: `${PALETTE.blue}66`,
            maxWidth: Math.max(110, vp.w - 12),
            bounds: pillBounds
          }
        );
      }
      ctx.restore();

      const summaryText = useGeo
        ? vp.w < 340
          ? `Geo+Normal: +${vane.cpGeoPressurePred.toFixed(2)}/${vane.cpGeoSuctionPred.toFixed(2)} (err=${vane.geoMlpError.toFixed(2)})`
          : `Geo+Normal Pred: +${vane.cpGeoPressurePred.toFixed(2)} / ${vane.cpGeoSuctionPred.toFixed(2)} (err=${vane.geoMlpError.toFixed(3)})`
        : vp.w < 340
        ? `Local MLP → ${vane.cpMlpLocalOnly.toFixed(2)} BOTH! (err=${vane.localMlpError.toFixed(2)})`
        : `Local MLP(x,y,sdf) → ${vane.cpMlpLocalOnly.toFixed(2)} for BOTH! (err=${vane.localMlpError.toFixed(3)})`;
      drawPillLabel(
        ctx,
        summaryText,
        vp.x + vp.w * 0.5,
        layout.botRightFrame.y + layout.botRightFrame.h - (isFullVane ? 18 : 13),
        {
          color: useGeo ? PALETTE.green : PALETTE.red,
          border: (useGeo ? PALETTE.green : PALETTE.red) + "66",
          font: '600 9px ui-monospace, SFMono-Regular, Menlo, monospace',
          maxWidth: Math.max(120, layout.botRightFrame.w - 16),
          bounds: { x: layout.botRightFrame.x, y: layout.botRightFrame.y, w: layout.botRightFrame.w, h: layout.botRightFrame.h }
        }
      );
    }

    // Handles with bounds clamping
    const handles = buildHandles(safe, state);
    for (const h of handles) {
      const focused = isHandleFocused(state, h.id);
      const accent =
        h.id === "probeX"
          ? PALETTE.purple
          : h.id === "sigmaScale"
          ? PALETTE.blue
          : useGeo
          ? PALETTE.green
          : PALETTE.red;
      const hBounds =
        h.id === "probeX"
          ? layout.topPlot
          : h.id === "sigmaScale"
          ? layout.botLeftFrame
          : layout.botRightFrame;
      drawDragHandle(ctx, h, {
        accent: focused ? accent : PALETTE.mute,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id,
        bounds: hBounds
      });
    }
  },
  Inspector: Lab06Inspector
};
