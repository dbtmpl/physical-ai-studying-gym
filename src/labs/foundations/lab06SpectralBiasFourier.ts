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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Spectral Bias & RFF",
      body: "High-speed air over a supersonic wing stays flat upstream, jumps abruptly across a razor-thin shock wave, and rings softly in a trailing wake. In this lab, you will explore why standard neural PDE surrogates blur sharp shocks, how Fourier features snap them into focus, when too much bandwidth backfires on noisy CAD meshes, and why symmetric walls need surface normals.",
      callout: "Live 24-unit coordinate MLP (Plain ReLU NTK bias vs Random Fourier Features), CAD coordinate jitter ringing, and 2-vane camber non-uniqueness without global geometry conditioning.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-setup",
      kicker: "Problem Setup",
      title: "1. Why Neural PDE Surrogates Blur Sharp Pressure Shocks",
      body: "On screen right now is a 1D slice of that pressure profile across normalized position $x \\in [0, 1]$. The dashed black curve is exact physical truth with a steep shock at $x = 0.38$. To replace slow PDE solvers during design loops, engineers fit a **coordinate MLP** $\\hat{y}_\\theta(x)$ (a neural network mapping raw position $x$ straight to pressure) by minimizing squared error $\\mathcal{L}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N (\\hat{y}_\\theta(x_i) - y_i)^2$ over `64` samples with **Adam**.\n\nThe solid orange curve shows this live 24-unit network alongside `ReLU Test MSE` (squared error on dense clean truth). Notice how orange matches the broad tilt quickly yet smears straight across the $x = 0.38$ shock. That blurring is not real fluid viscosity, but a neural training artifact called **spectral bias**, which we diagnose next.",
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
      body: "Slide 1 showed the plain ReLU network smoothing over the sharp $x = 0.38$ shock. To see why gradient descent stalls there, split the curve into Fourier sine waves ranging from broad gentle swells (low **wavenumber** $k = 1$) to tight rapid wiggles (high wavenumber $k = 16$). Carving a sharp cliff demands strong high-$k$ waves.\n\nDuring training, how fast a wide network shrinks error in wave mode $k$ is set by its **Neural Tangent Kernel (NTK)**, which measures how weight updates at one spot shift predictions elsewhere. Residual error in mode $k$ decays as $e^{-\\lambda_k t}$, where plain ReLU eigenvalues drop like $\\lambda_k \\sim 1/k^2$. Do a quick gut check: a sharp `k = 10` shock feature learns roughly $10^2 = 100$ times slower than a broad `k = 1` slope!\n\nBelow the curve, the **FFT Error Spectrum** plots $|\\hat{y}_k - y_k|$ across wavenumbers $k = 1..16$ on a $\\log_{10}$ scale from $10^{-4}$ to $10^0$. Tall orange bars lingering on the right prove plain ReLU is specifically stuck on high-$k$ detail. Next, we cure that bottleneck by changing how we feed $x$ into the network.",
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
      body: "Slide 2 revealed that plain ReLU starves high-$k$ waves because its NTK eigenvalues decay as $1/k^2$. How do we fix that without making the network bigger? Before the first hidden layer, we pass each raw coordinate $x$ through fixed sine and cosine waves, $\\gamma(x) = [\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$. Here $B$ is a fixed table of random base frequencies drawn once, and **bandwidth** $\\sigma$ scales how fast those input waves wiggle. This input lift is called **Random Fourier Features (RFF)**.\n\nPresenting $x$ through oscillating waves creates a shift-invariant Fourier kernel whose NTK learning speeds stay flat across wavenumbers up to scale $\\sigma$. On screen right now at moderate $\\sigma = 5.5$, the solid blue RFF curve snaps cleanly onto both the $x = 0.38$ shock and the trailing wake ripples.\n\nEvery blue high-$k$ FFT error bar drops far below orange ReLU using the exact same 24-unit MLP. That raises a natural follow-up question for Slide 4: if raising $\\sigma$ helps so much, what breaks when $\\sigma$ goes too high?",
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
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 },
      manimVideo: {
        src: "manim/lab06_rff_helix_shock_lift.mp4",
        caption:
          "Lifting a 1D coordinate onto a multi-turn 3D Fourier helix lets a simple linear readout carve sharp shock waves that plain low-frequency ReLU networks blur."
      }
    },
    {
      id: "intro-4-roadmap",
      kicker: "Two Deeper Traps",
      title: "4. Beyond Blurry Shocks: Noise Ringing and Symmetric Geometry",
      body: "Slide 3 showed moderate Fourier bandwidth snapping cleanly onto sharp shocks. Unfortunately, real meshes exported from **CAD** (Computer-Aided Design) carry slight coordinate or sensor **jitter** $\\delta$, nudging the gray training dots off the clean curve.\n\nLook at the jagged blue curve on screen right now at extreme bandwidth $\\sigma = 16$. Instead of stopping at the true shock, the network wiggles wildly between dots to memorize noise, an artifact called **Runge-Gibbs ringing**. As a quick gut check, differentiating a frequency-$k$ sine ripple multiplies its height by $2\\pi k$, so even a tiny high-$k$ wiggle explodes **Sobolev slope error** $\\|\\nabla e\\| = (\\int |d\\hat{y}/dx - dy/dx|^2 dx)^{1/2}$ and ruins derived heat fluxes and wall shear stresses.\n\nIn the guided experiments ahead, you will test ReLU spectral bias, tune RFF bandwidth $\\sigma$, trigger this ringing trap under CAD jitter, and then enter a 2D **2-vane turbine channel** where identical local coordinates collide across symmetric walls until surface normals restore uniqueness.",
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
      body: "Slide 2 linked plain ReLU's blurry shock to its decaying Neural Tangent Kernel spectrum. Right now, the 24-unit coordinate MLP has trained for only `60` **Adam Epochs**, leaving the orange curve visibly smeared across the dashed black shock at $x = 0.38$ (marked by the vertical purple probe).\n\nA teammate inspects that `60`-epoch snapshot and argues that the blurry cliff is merely under-training: running Adam for several times as many epochs will snap the orange curve crisp across both the $x = 0.38$ shock and the trailing wake ripples. Put that under-training claim to the test in the long-training regime and inspect the live probe across the shock.",
      tryPrompt:
        "Test the under-training hypothesis by evaluating plain ReLU in the long-training regime and probing truth versus prediction at the $x = 0.38$ shock.",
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
          "Evaluate plain ReLU under an extended training budget to test whether extra optimization alone resolves the sharp shock.",
        hint: "If plain ReLU is only under-trained at `60` epochs, what happens to the orange cliff at $x = 0.38$ and `High-k MSE` when you multiply the **Adam Epochs** budget severalfold?",
        check: (_sim, params) => Number(params.trainEpochs ?? 60) >= 280,
        progressText: (sim, params) => {
          const r = ensureResult(sim, params);
          return `Epochs: ${Math.round(Number(params.trainEpochs ?? 60))} · High-k MSE: ${r.relu.highKMse.toExponential(1)}`;
        }
      },
      takeaway:
        "Plain ReLU coordinate MLPs suffer strong NTK spectral bias, smoothing over steep shocks even after hundreds of Adam training epochs.",
      whyExplanation:
        "Extending optimization far into the long-training regime refuted the under-training hypothesis. Because plain ReLU's Neural Tangent Kernel eigenvalues decay as $\\lambda_k \\sim k^{-2}$, its Gram condition number grows like $k_{\\max}^2$, causing sharp $k = 10$ shock modes to converge roughly `100` times slower than broad slopes even under Adam. The honest tradeoff: this built-in low-frequency smoothing can actually help resist noise on gentle fields, yet makes plain coordinate MLPs poorly suited for sharp shocks or boundary layers.",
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
          body: "In Step 1, giving plain ReLU hundreds of extra training epochs still left the $x = 0.38$ shock blurred. **Random Fourier Features (RFF)** break that bottleneck at the input layer by lifting $x$ through fixed waves scaled by **bandwidth** $\\sigma$: $\\gamma(x) = [\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$. That creates the shift-invariant kernel $K_\\gamma(x, x') = \\frac{1}{m}\\sum_{j=1}^m \\cos(2\\pi\\sigma b_j(x - x'))$.\n\nAt low $\\sigma = 1.0$ right now, the input waves oscillate too slowly to carve a steep cliff, so blue RFF looks nearly as blurry as orange ReLU. Below the curve, the **FFT Error Spectrum** plots error magnitude $|\\hat{e}_k|$ across wavenumbers $k = 1..16$ on a $\\log_{10}$ scale right above the interactive $\\sigma$ rail. Next, you will test whether tuning $\\sigma$ alone lets this same 24-unit MLP conquer the shock.",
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
      body: "Both 24-unit networks now start on equal footing: with Fourier bandwidth at $\\sigma = 1.0$, blue RFF blurs the $x = 0.38$ shock almost as badly as orange ReLU and its high-$k$ FFT error bars sit nearly just as tall.\n\nA colleague inspects this $\\sigma = 1.0$ failure and concludes that a 24-unit MLP simply lacks enough neurons to represent a sharp discontinuity and wake ripples, regardless of how coordinates are encoded. Test that capacity-limit claim by exploring the **Fourier Scale** $\\sigma$ to see whether input-frequency tuning alone resolves the shock and drives high-$k$ blue error cleanly below plain ReLU.",
      tryPrompt:
        "Falsify the capacity-limit claim by finding a Fourier scale $\\sigma$ where the same 24-unit MLP sharply resolves the shock and beats plain ReLU across high-wavenumber modes.",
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
          "Find a Fourier bandwidth regime where RFF resolves the shock and wake cleanly, beating plain ReLU on both test MSE and high-wavenumber error.",
        hint: "At $\\sigma = 1.0$, the input sinusoids oscillate too slowly to carve a steep cliff; how do the blue high-$k$ FFT error bars and `RFF Test MSE` respond as you tune $\\sigma$ to match the shock's spatial frequency?",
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
          "Two identical 24-unit RFF MLPs train on a clean signal whose dominant shock energy extends up to wavenumber $k = 10$: Model A uses $\\sigma = 0.5$ and Model B uses $\\sigma = 6.0$. Why does Model A still blur the shock despite using sine and cosine features?",
        options: [
          "Its induced Fourier NTK spectrum $\\hat{K}_\\gamma(k) \\propto \\exp(-k^2 / (2\\sigma^2))$ cuts off exponentially far below $k = 10$, starving high-wavenumber eigenvalues.",
          "Sine and cosine embeddings only work when $\\sigma$ is an exact integer multiple of $k$.",
          "Low $\\sigma$ turns off backpropagation through the hidden ReLU layers during Adam updates.",
          "At $\\sigma = 0.5$, the network overfits inter-sample noise and triggers Runge-Gibbs ringing."
        ],
        correctIndex: 0,
        hint: "Check how the stationary Gaussian Fourier kernel spectrum $\\hat{K}_\\gamma(k) \\propto \\exp(-k^2 / (2\\sigma^2))$ behaves at $k = 10$ when $\\sigma = 0.5$ versus $\\sigma = 6.0$?",
        explanation:
          "Random Fourier features do not magically remove spectral bias for arbitrary $\\sigma$; they replace ReLU's fixed $k^{-2}$ decay with a tunable Gaussian passband of width $\\sigma$. At $\\sigma = 0.5$, eigenvalues at $k = 10$ are exponentially suppressed, whereas $\\sigma = 6.0$ flattens the kernel across $k = 1..10$."
      },
      takeaway:
        "Lifting coordinates through Random Fourier Features tunes NTK bandwidth directly via $\\sigma$ so standard MLPs can resolve sharp shocks.",
      whyExplanation:
        "Finding a moderate bandwidth $\\sigma$ refuted the neuron-count hypothesis: the exact same 24-unit MLP snapped onto both the $x = 0.38$ shock and wake ripples once $\\sigma$ widened the shift-invariant Fourier kernel and lifted high-$k$ NTK eigenvalues across $k \\ge 5$. The engineering tradeoff: widening $\\sigma$ narrows the kernel's spatial support, which improves resolution on clean shocks yet increases sensitivity to measurement noise, the exact trap tested next.",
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
          body: "Step 2 showed that widening $\\sigma$ resolves clean shocks dramatically. So why not set $\\sigma$ as high as possible on every physics dataset? Real industrial meshes exported from **CAD** (Computer-Aided Design) carry slight coordinate or sensor **jitter** $\\delta$, nudging the `64` gray training dots slightly above and below the clean curve.\n\nKeep two error scores separate here. `Train MSE` measures error on those noisy gray dots, while `Test MSE` measures error on dense unseen clean truth. When $\\sigma$ exceeds the real signal bandwidth, the flexible Fourier basis wiggles wildly between dots to interpolate noise, an overfitting artifact called **Runge-Gibbs ringing**.\n\nEven while noisy `Train MSE` keeps falling, clean `Test MSE` climbs back up and **Sobolev slope error** $\\|\\nabla e\\|$ explodes, wrecking derived heat flux and wall shear stress. Next, you will put the 'more bandwidth is always better' rule to the test.",
          callout:
            "Compare `Train MSE` against clean `Test MSE` and `Slope ||∇e||`: overfitting CAD noise lowers training error while making clean test error and slopes far worse.",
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
      body: "On screen right now, realistic **CAD Sample Jitter** ($\\delta = 0.06$) shifts the `64` gray training dots off the dashed black truth. At moderate bandwidth $\\sigma = 5.5$, blue RFF still tracks the shock cleanly while averaging through the mesh jitter.\n\nA developer extrapolates from Step 2 and claims that pushing Fourier bandwidth $\\sigma$ even higher under this CAD jitter must always improve surrogate fidelity whenever `Train MSE` keeps dropping. Keeping realistic CAD jitter active ($\\delta \\ge 0.05$), test whether you can falsify that claim and expose a regime where clean `Test MSE` reverses above noisy `Train MSE`.",
      tryPrompt:
        "Keeping realistic CAD jitter active, falsify the 'more bandwidth is always better' claim by finding a regime where clean Test MSE reverses above noisy Train MSE.",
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
          "Under active CAD jitter, expose the noise-ringing regime where clean Test MSE exceeds noisy Train MSE.",
        hint: "While keeping CAD sample jitter active, what happens to the blue curve between the jittered gray dots, and to clean Test MSE versus noisy Train MSE, when the Fourier basis oscillates faster than the sample spacing?",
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
          "An over-tuned RFF surrogate fits noisy CAD dots by adding a tiny spurious ripple $e(x) = 0.02\\sin(2\\pi k x)$ at wavenumber $k = 15$. Why does its Sobolev slope error $\\|\\nabla e\\|$ explode even though pointwise value error stays below `0.02`?",
        options: [
          "Differentiating $\\sin(2\\pi k x)$ multiplies the ripple amplitude by $2\\pi k \\approx 94$, turning a `0.02` value error into a `~1.88` derivative spike.",
          "Pointwise MSE ignores all errors located inside the trailing wake $x > 0.5$.",
          "Large $\\sigma$ divides the spatial gradient by $2\\pi k$, making the true shock slope appear infinitely steep.",
          "CAD jitter shifts the $x = 0.38$ shock physically to the right boundary $x = 1$."
        ],
        correctIndex: 0,
        hint: "Take the derivative $\\frac{d}{dx}[0.02\\sin(2\\pi k x)]$ with respect to $x$: what factor scales the ripple amplitude at $k = 15$?",
        explanation:
          "In Fourier space, taking one spatial derivative multiplies mode $k$ by $2\\pi k$, so the Sobolev $H^1$ energy weights mode $k$ by $4\\pi^2 k^2$. A tiny `0.02` inter-sample wiggle at $k = 15$ creates a massive $0.02 \\times 30\\pi \\approx 1.88$ slope error, corrupting physical fluxes and stresses."
      },
      takeaway:
        "Over-tuned Fourier bandwidth under noisy CAD samples triggers Runge-Gibbs ringing, reversing the train-test gap and spiking derivative error.",
      whyExplanation:
        "Driving $\\sigma$ into the extreme high-frequency regime under active CAD jitter falsified the monotonic-bandwidth claim and revealed the frequency-domain bias-variance tradeoff. Once input harmonics oscillate faster than sample spacing, the MLP memorizes point jitter between nodes, driving noisy `Train MSE` down while clean `Test MSE` reverses higher and Sobolev derivative error $\\|\\nabla e\\|$ surges by factor $2\\pi k$. Practical physics surrogates therefore match $\\sigma$ to the physical spectrum and pair it with Sobolev derivative supervision or spectral mode truncation.",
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
          body: "Steps 1 through 3 mastered 1D frequency resolution and noise tradeoffs. Now we move to a 2D fluid passage between two curved turbine blades. Blade bend is set by **camber** $\\kappa$, and chord position $x_c$ runs from `0` (leading nose) to `1` (trailing tail). Incoming air enters from left to right. Because the curved channel turns the flow, the upper orange wall feels positive pressure ($C_p > 0$, labeled $P_+$), where **pressure coefficient** $C_p$ is dimensionless push relative to ambient flow, while the lower blue wall feels negative suction ($C_p < 0$, labeled $P_-$).\n\nLook at the vertical dashed line linking one orange dot near the upper wall and one blue dot near the lower wall. A common local geometric feature is the **signed distance function** $\\mathrm{sdf}$, which stores only the shortest scalar distance to the nearest solid wall.\n\nBecause both dots sit equally close to their walls at the same chord slice, scalar $\\mathrm{sdf}$ alone cannot tell which side of the passage a point belongs to. Next, we see why even infinite Fourier bandwidth cannot break this collision.",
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
          body: "Here is why even infinite Fourier bandwidth $\\sigma$ cannot solve the 2-vane channel from local coordinates alone. A deterministic neural network is a single-valued function: feed it the exact same input tuple twice, and it can return only **one** output number. When opposite walls in a symmetric channel present identical local $(x, y, \\mathrm{sdf})$ features, squared-error training forces the MLP to output their midpoint $\\frac{1}{2}(C_p(P_+) + C_p(P_-))$ for both walls, an unavoidable failure called **identical-input collapse**.\n\nHow do modern neural CFD models like GeoTransolver break this tie? They inject **outward surface normals** $\\mathbf{n}_\\Gamma$ (unit arrows pointing perpendicular out of each wall into the fluid, shown in green on screen) alongside global geometry tokens for blade camber and orientation.\n\nAs a quick gut check, the upper wall's normal points downward while the lower wall's normal points upward, so their input vectors immediately become distinct. Next, you will test what breaks this collision on the live channel.",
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
      body: "Right now the coordinate MLP sees only local $(x, y, \\mathrm{sdf})$ inputs along the 2-vane turbine channel. Compare the true $C_p$ values against the predicted $\\hat{y}$ readouts on upper orange $P_+$ and lower blue $P_-$: both walls collapse to the exact same averaged number, leaving `2-Vane Cp Err` very large.\n\nAn aerodynamicist conjectures that increasing **2-Vane Camber** $\\kappa$ to widen the physical pressure difference between the two blades will help the local $(x, y, \\mathrm{sdf})$ network separate them. Test that conjecture along the chord probe $x_c$, then identify which input change actually collapses `2-Vane Cp Err` near zero.",
      tryPrompt:
        "Test whether changing blade camber resolves the 2-vane pressure collision along the chord, then supply the missing geometric context needed to drive `2-Vane Cp Err` near zero.",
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
          "Resolve the 2-vane identical-input collapse so the surrogate separates pressure and suction faces with `2-Vane Cp Err` near zero.",
        hint: "Why does increasing blade camber $\\kappa$ still leave upper $P_+$ and lower $P_-$ with the exact same local $(x, y, \\mathrm{sdf})$ tuple, and which available conditioning feature distinguishes opposite wall orientations?",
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
        "Your test disproved the camber conjecture: stronger camber widens $|C_p(P_+) - C_p(P_-)|$ and actually increases the local-only Bayes error floor $\\frac{1}{2}|C_p(P_+) - C_p(P_-)|$ because opposite walls still map to identical $(x, y, \\mathrm{sdf})$ tuples. Enabling outward surface normals $\\mathbf{n}_\\Gamma$ and global geometry conditioning separates the two faces cleanly into a one-to-one mapping. The engineering tradeoff: computing reliable normals and global geometry tokens adds mesh preprocessing and attention overhead (as in GeoTransolver), yet is indispensable on symmetric blades and thin trailing edges.",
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
      title: "Quantitative NTK Convergence Scaling",
      question:
        "For a plain ReLU coordinate MLP whose NTK eigenvalues decay as $\\lambda_k \\sim k^{-2}$, suppose the broad $k = 1$ background slope drops to `1%` residual error in `20` steps of gradient flow. Roughly how many steps does a fine $k = 8$ wake ripple need under the same gradient flow?",
      options: [
        "Roughly `160` steps ($8\\times$ slower), because convergence time scales linearly with wavenumber $k$.",
        "Roughly `1,280` steps ($64\\times$ slower), because mode decay rate scales as $1/k^2$ so convergence time grows as $k^2$.",
        "Roughly `60` steps ($3\\times$ slower), because convergence time grows logarithmically as $\\log_2 k$.",
        "Exactly `20` steps, because gradient flow reduces every Fourier mode simultaneously at the same rate."
      ],
      correctIndex: 1,
      hint: "In $e^{-\\lambda_k t}$ with $\\lambda_k \\propto k^{-2}$, by what factor does $t$ need to grow to keep $\\lambda_k t$ constant when $k$ increases from `1` to `8`?",
      explanation:
        "Reaching the same fractional decay $e^{-\\lambda_k t}$ requires $t \\propto 1/\\lambda_k \\propto k^2$. Raising wavenumber from $k = 1$ to $k = 8$ multiplies convergence time by $8^2 = 64$, turning `20` steps into roughly `1,280` steps."
      ,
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
      title: "Why Value MSE Misses Flux Errors",
      question:
        "An engineer validates a neural temperature surrogate $\\hat{T}(x)$ on a heat-transfer problem, observes pointwise value MSE of `1e-4`, and concludes that predicted heat flux $q = -k_{\\text{cond}}\\nabla \\hat{T}$ must also be accurate to `1e-4`. What is the flaw in their conclusion?",
      options: [
        "Pointwise MSE always overestimates derivative error by a factor of $2\\pi$.",
        "Heat flux depends only on the spatial average of $\\hat{T}$, never on its local slope.",
        "High-frequency ringing of tiny amplitude $\\epsilon$ at wavenumber $m$ contributes only $O(\\epsilon^2)$ to value MSE yet contributes $O(m^2 \\epsilon^2)$ to Sobolev gradient error $\\|\\nabla e\\|^2$, wrecking derived fluxes.",
        "Squared-error loss automatically minimizes $\\|\\nabla e\\|$ whenever $N \\ge 64$ sample points are used."
      ],
      correctIndex: 2,
      hint: "In Fourier space, how does the $H^1$ Sobolev norm $\\sum_m (1 + 4\\pi^2 m^2)|\\hat{e}_m|^2$ weight a small high-$m$ ripple compared to pointwise $L^2$ error $\\sum_m |\\hat{e}_m|^2$?",
      explanation:
        "Differentiating a spurious ripple at wavenumber $m$ multiplies its amplitude by $2\\pi m$ and its squared slope error by $4\\pi^2 m^2$. A surrogate with tiny pointwise MSE can still exhibit wild inter-sample slopes that destroy derived physical quantities like heat flux and wall shear stress."
      ,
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
      title: "Diagnosing Over-Tuned RFF Bandwidth",
      question:
        "You train an RFF surrogate on a CAD mesh carrying coordinate jitter $\\delta = 0.06$. Which diagnostic signature proves that your chosen bandwidth $\\sigma$ has entered the Runge-Gibbs noise-overfitting regime?",
      options: [
        "Both noisy Train MSE and clean Test MSE remain equally high across $k = 1..16$, indicating spectral underfitting.",
        "Clean Test MSE falls far below noisy Train MSE because the high-frequency Fourier basis automatically denoises CAD jitter.",
        "Low-wavenumber $k = 1$ error spikes while Sobolev slope error $\\|\\nabla e\\|$ drops toward zero.",
        "Noisy Train MSE drops very low while clean Test MSE reverses above Train MSE and Sobolev slope error $\\|\\nabla e\\|$ spikes sharply."
      ],
      correctIndex: 3,
      hint: "When a high-$\\sigma$ Fourier basis weaves rapidly between jittered gray training dots, how do error right at the noisy dots (`Train MSE`), error on clean unseen truth (`Test MSE`), and slope error $\\|\\nabla e\\|$ diverge?",
      explanation:
        "Over-tuned bandwidth lets the MLP memorize point-to-point CAD jitter: `Train MSE` on the noisy dots drops while inter-sample ringing drives clean unseen `Test MSE` above `Train MSE` and spikes Sobolev gradient error $\\|\\nabla e\\|$."
      ,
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
        "In the symmetric 2-vane turbine channel, a student observes high `2-Vane Cp Err` from a local $(x, y, \\mathrm{sdf})$ MLP and proposes either doubling hidden width or raising RFF bandwidth $\\sigma$ from `5.5` to `16`. Why will neither change break the error floor?",
      options: [
        "Opposite channel walls feed identical local $(x, y, \\mathrm{sdf})$ tuples into the network, so no deterministic function can return two distinct $C_p$ values regardless of width or $\\sigma$.",
        "Increasing $\\sigma$ restricts Fourier features to 1D domains and cannot evaluate 2D $(x, y)$ coordinates.",
        "Doubling hidden width lowers the NTK eigenvalues on curved boundaries, preventing Adam from converging.",
        "Raising $\\sigma$ forces $\\mathrm{sdf}$ to become negative on both pressure and suction faces."
      ],
      correctIndex: 0,
      hint: "How many distinct scalar outputs can any single-valued function $f(x, y, \\mathrm{sdf})$ produce when two different walls share the exact same input vector?",
      explanation:
        "This failure is an input-identifiability limit, not a capacity or spectral-bias limit. Because opposite walls share identical local $(x, y, \\mathrm{sdf})$ inputs, even an infinitely wide network with arbitrary $\\sigma$ has irreducible Bayes risk $\\mathrm{Var}(C_p \\mid x, y, \\mathrm{sdf}) > 0$ until surface normals $\\mathbf{n}_\\Gamma$ and global geometry make the inputs distinct."
      ,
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
      title: "Bayes-Optimal Prediction Under Input Collision",
      question:
        "At chord slice $x_c = 0.5$, the upper pressure wall has true $C_p = +0.60$ and the lower suction wall has true $C_p = -0.40$, both presenting the exact same local $(x, y, \\mathrm{sdf})$ input with equal frequency. Under MSE loss, what does the Bayes-optimal local-only MLP predict, and how do outward normals $\\mathbf{n}_\\Gamma$ fix it?",
      options: [
        "It predicts $+0.60$ on both walls because positive pressures dominate squared error; normals invert the sign on the lower wall.",
        "It oscillates randomly between $+0.60$ and $-0.40$ at inference time; normals freeze the random seed.",
        "It predicts the conditional mean $+0.10$ for both walls (leaving `0.50` error on each); opposite unit normals $\\mathbf{n}_\\Gamma$ make the two input vectors distinct so both pressures can be predicted accurately.",
        "It predicts $0.00$ for both walls because MSE cancels positive and negative targets; normals rescale $\\mathrm{sdf}$ by camber $\\kappa$."
      ],
      correctIndex: 2,
      hint: "What single constant $c$ minimizes $(c - 0.60)^2 + (c - (-0.40))^2$, and what geometric vector points in opposite directions on the upper versus lower blade walls?",
      explanation:
        "Under squared error, the unique minimizer for two equally weighted targets $+0.60$ and $-0.40$ sharing one input is their average $(0.60 - 0.40)/2 = +0.10$, leaving `0.50` error on every point. Appending outward unit normals $\\mathbf{n}_\\Gamma$ separates upper and lower wall inputs so the mapping becomes one-to-one."
      ,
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
      slideIds: ["intro-0-overview", "intro-1-setup"],
      title: "Coordinate MLPs, Implicit Neural Fields & PINN Residual Amplification",
      category: "architecture",
      markdown:
        "Coordinate MLPs (implicit neural representations and PINN backbones) map spatial coordinates $\\mathbf{x} \\in \\mathbb{R}^d$ directly to field values [@raissi2019pinn; @tancik2020fourier]. While mesh-free evaluation handles complex CAD domains without structured grids, standard ReLU MLPs represent piecewise-linear functions whose spectral energy decays rapidly. In physics-informed losses containing PDE derivatives like $\\nabla^2 u$, spectral bias is doubly harmful because second derivatives weight high wavenumbers by $k^4$, stalling shock and boundary-layer convergence unless input embeddings or multi-scale features are introduced.",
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
        "In the infinite-width lazy-training limit, gradient flow on squared loss evolves the residual $\\mathbf{e}(t) = \\hat{\\mathbf{y}}(t) - \\mathbf{y}$ linearly under the Neural Tangent Kernel $K(x, x') = \\nabla_\\theta f(x)^\\top \\nabla_\\theta f(x')$ [@tancik2020fourier]. Projecting onto NTK eigenfunctions yields $\\hat{e}_k(t) = e^{-\\lambda_k t}\\hat{e}_k(0)$. Because a plain ReLU MLP defines a dot-product kernel on $\\mathbb{S}^{d-1}$, spherical harmonic analysis proves its eigenvalues decay polynomially as $\\lambda_k \\sim k^{-d}$ (roughly $k^{-2}$ in 1D/circle projections), starving high-wavenumber shock harmonics by orders of magnitude relative to smooth modes.",
      formula:
        "\\frac{d\\mathbf{e}}{dt} = -K\\,\\mathbf{e} \\implies \\hat{e}_k(t) = e^{-\\lambda_k t}\\,\\hat{e}_k(0), \\qquad \\lambda_k^{\\text{ReLU}} \\sim k^{-2}",
      citations: ["tancik2020fourier"]
    },
    {
      id: "dd-intro-3-rff-preview",
      slideId: "intro-3-rff-preview",
      title: "Bochner's Theorem, Stationary RFF Kernels & Monte Carlo Variance",
      category: "theory",
      markdown:
        "By Bochner's theorem, every continuous shift-invariant kernel $K(x - x')$ is the Fourier transform of a non-negative spectral measure [@tancik2020fourier]. Drawing $m$ frequencies $b_j \\sim \\mathcal{N}(0, 1)$ and encoding $\\gamma(x) = m^{-1/2}[\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$ yields a Monte Carlo approximation to the stationary Gaussian kernel $\\exp(-2\\pi^2\\sigma^2(x - x')^2)$ whose variance shrinks as $O(1/m)$. Composing this stationary input kernel with a ReLU MLP produces a shift-invariant NTK whose passband scales linearly with $\\sigma$, letting standard optimizers learn high-$k$ features uniformly across the domain.",
      formula:
        "\\gamma(x) = \\frac{1}{\\sqrt{m}}\\begin{bmatrix}\\cos(2\\pi \\sigma B x) \\\\ \\sin(2\\pi \\sigma B x)\\end{bmatrix}, \\qquad \\mathbb{E}_B[\\gamma(x)^\\top \\gamma(x')] = e^{-2\\pi^2 \\sigma^2 (x - x')^2}",
      citations: ["tancik2020fourier"]
    },
    {
      id: "dd-intro-4-roadmap",
      slideId: "intro-4-roadmap",
      title: "Decomposing Surrogate Failure: Spectral Bias, Aliasing & Identifiability",
      category: "systems",
      markdown:
        "Industrial neural PDE surrogates fail along three orthogonal axes that require separate architectural remedies [@czarnecki2017; @geotransolver2025]. Too-low $\\sigma$ creates approximation/optimization bias on shocks; pushing $\\sigma$ past the Nyquist sampling limit $\\sigma_{\\text{Nyq}} \\sim 1/(2\\Delta x)$ under CAD jitter $\\delta > 0$ aliases high-frequency basis waves onto sample noise and explodes gradients; and missing orientation features ($\\mathbf{n}_\\Gamma, \\mathbf{z}_{\\text{global}}$) leaves a non-zero Bayes risk floor that neither wider networks nor cleaner optimization can ever eliminate.",
      formula:
        "\\text{Error} = \\underbrace{\\text{Spectral Bias}}_{\\text{too low } \\sigma} + \\underbrace{\\text{Jitter Ringing}}_{\\sigma \\gg 1/(2\\Delta x),\\; \\delta > 0} + \\underbrace{\\text{Input Non-Uniqueness}}_{\\text{missing } \\mathbf{n}_\\Gamma, \\mathbf{z}_{\\text{global}}}",
      citations: ["czarnecki2017", "geotransolver2025"]
    },
    {
      id: "dd-step-1-ntk-spectral-bias",
      slideId: "ntk-spectral-bias",
      title: "Condition Number of the ReLU Gram Matrix Across Wavenumbers",
      category: "theory",
      markdown:
        "Because the ratio between the largest and $k$-th NTK eigenvalue scales as $\\kappa_K(k) = \\lambda_1 / \\lambda_k \\sim k^2$, resolving a $k = 16$ wake mode under gradient flow takes roughly `256` times more iterations than fitting the $k = 1$ background slope [@tancik2020fourier]. Even though adaptive optimizers like Adam normalize per-weight gradient scales diagonally, they cannot invert the dense off-diagonal spatial coupling of the ReLU Gram matrix, leaving sharp discontinuities under-resolved across realistic training budgets.",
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
        "Random Fourier Features act pointwise on coordinates to recondition a coordinate MLP's NTK spectrum [@tancik2020fourier], whereas a **Fourier Neural Operator (FNO)** maps whole input functions to output functions by applying FFT, multiplying modes $|k| \\le k_{\\max}$ by learned complex weights $R_\\phi$, and inverting [@li2021fno]. Notice the systems tradeoff: RFF supports arbitrary unstructured CAD point clouds at $O(N)$ cost yet requires re-training or conditioning for each new geometry, whereas FNO learns resolution-invariant operators across entire PDE families but assumes regular grids unless paired with geometry-aware transforms.",
      formula:
        "(\\mathcal{K}v)(x) = \\mathcal{F}^{-1}\\!\\Big(R_\\phi \\cdot (\\mathcal{F}v)\\Big)(x), \\qquad |k| \\le k_{\\max}",
      citations: ["tancik2020fourier", "li2021fno"]
    },
    {
      id: "dd-step-2-random-fourier-features",
      slideId: "random-fourier-features",
      title: "Matching RFF Passband σ to Target Spectral Decay & Aliasing",
      category: "theory",
      markdown:
        "In the Fourier domain, the induced Gaussian kernel spectrum decays as $\\hat{K}_\\gamma(k) \\propto \\exp(-k^2 / (2\\sigma^2))$ [@tancik2020fourier]. Choosing $\\sigma$ therefore acts as an explicit Tikhonov-like spectral prior: if $\\sigma$ sits far below the shock's active bandwidth, high-$k$ modes remain exponentially damped; if $\\sigma$ matches the physical signal band (around `4` to `8` here), the empirical NTK spectrum flattens across $k = 1..16$. Pushing $\\sigma$ far above the sample density creates an ill-conditioned interpolation kernel that oscillates wildly between training nodes.",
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
        "In fluid and thermal engineering, downstream quantities depend directly on spatial derivatives: Fourier's law sets heat flux $q = -k\\,\\nabla T$, Newton's viscosity law sets wall shear stress $\\tau_w = \\mu\\,\\partial u / \\partial n$, and momentum balance relies on pressure gradients $\\nabla p$ [@anderson2010; @czarnecki2017]. By Parseval's identity, the Sobolev $H^1$ squared error weights wavenumber $k$ by $(1 + 4\\pi^2 k^2)$, so a tiny $O(\\epsilon)$ inter-sample ripple at frequency $k$ amplifies derivative error by $2\\pi k\\epsilon$ and corrupts physical loads.",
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
        "When high-$\\sigma$ Fourier features meet sample jitter $\\delta > 0$, unconstrained MLPs memorize inter-sample noise and suffer a generalization reversal ($\\text{MSE}_{\\text{test}} > \\text{MSE}_{\\text{train}}$). **Sobolev training** [@czarnecki2017] suppresses inter-sample wiggles by adding explicit gradient supervision $\\lambda_\\nabla \\|\\nabla_x \\hat{y} - \\nabla_x y\\|_2^2$ (requiring ground-truth or adjoint derivatives), while FNO [@li2021fno] enforces a hard low-pass cutoff $|k| \\le k_{\\max}$ and multi-scale RFF assigns smaller weights to higher-frequency bands.",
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
        "In a curved turbomachinery cascade, turning fluid along streamline curvature radius $R_c$ requires a normal pressure gradient balancing centripetal acceleration: $\\partial p / \\partial n = \\rho V^2 / R_c$ [@dixon2014turbo; @anderson2010]. Consequently, the concave pressure wall develops elevated static pressure ($C_p > 0$) while the convex suction wall accelerates flow to lower static pressure ($C_p < 0$). Integrating $(C_p(P_+) - C_p(P_-))$ along the chord yields the net blade lift and shaft torque, so averaging the two walls erases the entire aerodynamic load.",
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
        "Under squared-error loss, the Bayes-optimal predictor given local feature vector $\\mathbf{z} = (x, y, \\mathrm{sdf})$ is the conditional expectation $\\mathbb{E}[C_p \\mid \\mathbf{z}]$ [@geotransolver2025]. Whenever two opposite faces map to the exact same $\\mathbf{z}$, the unique minimizer outputs $\\frac{1}{2}(C_p(P_+) + C_p(P_-))$, leaving irreducible Bayes risk $\\mathrm{Var}(C_p \\mid \\mathbf{z}) = \\frac{1}{4}(C_p(P_+) - C_p(P_-))^2 > 0$ that increases quadratically with camber $\\kappa$. Appending outward surface normals $\\mathbf{n}_\\Gamma$ makes the conditioning sigma-algebra fine enough to drive conditional variance to zero.",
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
        "In 3D external aerodynamics and multi-blade turbomachinery cascades, local coordinates and unsigned or signed wall distances collide across thin trailing edges, symmetric wing skins, and adjacent passages [@wu2024transolver; @geotransolver2025]. **GeoTransolver** combines local surface normals $\\mathbf{n}_\\Gamma$ with multi-scale global geometry tokens $\\mathbf{z}_{\\mathrm{global}}$ broadcast into learned physics-attention slices, giving every mesh node awareness of global body orientation and inflow direction at $O(N \\cdot M)$ linear complexity in mesh nodes $N$ (with $M \\ll N$ physics slices).",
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
