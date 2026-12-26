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
      title: "Why Neural PDE Surrogates Blur Sharp Pressure Shocks",
      body: "Fast neural surrogates must predict sharp pressure shocks and wakes without blurring them or overfitting noisy CAD meshes. On this 1D shock-tube profile (`x ∈ [0, 1]`), the dashed black curve is truth: flat, jumping sharply at `x = 0.38`, then rippling smoothly in a wake. A live 24-unit **coordinate MLP** (neural network mapping position `x` to `ŷ(x)`) learns 64 sample dots via **Adam** gradient updates; **`ReLU Test MSE`** measures its squared error against dense clean truth.",
      callout: "Orange Plain ReLU learns the broad slope quickly, yet blurs straight across the sharp x = 0.38 shock.",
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
      title: "Reading the FFT Error Spectrum (Why Cliffs Stay Blurry)",
      body: "Think of gradient descent as sculpting a curve out of smooth waves from broad (`k = 1`) to tiny (`k = 16`). For a plain ReLU network, its **Neural Tangent Kernel (`NTK`)** shrinks error in mode `k` like `exp(−λ_k t)`, where `λ_k ~ 1/k²`: a sharp `k = 10` shock shrinks **100× slower** than a broad `k = 1` slope! Below, the **FFT Error Spectrum** splits the prediction error `ŷ(x) − y_true(x)` by wavenumber `k` on a `log₁₀` scale (`10⁻⁴` tiny to `10⁻¹` large), proving tall orange bars stay stuck on the right.",
      callout: "Tall orange bars on the right side of the FFT chart prove plain ReLU struggles specifically with steep high-k jumps.",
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
      title: "Fixing Blurry Cliffs With Sine/Cosine Inputs (RFF)",
      body: "**Random Fourier Features (`RFF`)** cure plain ReLU's spectral bias by lifting position `x` into fixed sine and cosine harmonics `[cos(2πσBx), sin(2πσBx)]`, where `B` is a fixed random frequency matrix and **bandwidth `σ`** sets the highest oscillation scale. At moderate `σ = 5.5`, blue RFF flattens the **Neural Tangent Kernel (`NTK`)** learning speed across wavenumbers `k = 1..16`, snapping the blue curve onto the `x = 0.38` **shock** and trailing **wake ripples** while dropping high-`k` blue FFT bars far below orange ReLU.",
      callout: "Blue RFF resolves both the steep x = 0.38 shock and the wake ripples without changing the MLP optimizer.",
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
      kicker: "Lab Roadmap",
      title: "Two Traps Beyond Blurry Shocks: Noise Ringing and Symmetric Shapes",
      body: "High bandwidth `σ` also carries a hidden trap: when real CAD points include tiny measurement jitter `δ`, cranking `σ = 16` makes the blue curve wiggle wildly between sample dots (**overfitting / Runge-Gibbs ringing**, spiking slope error `||∇e||`). Steps 1–3 master ReLU spectral bias, RFF bandwidth `σ`, and CAD jitter; then Step 4 switches to a **2-vane channel** where identical local coordinates collide unless geometry context breaks symmetry.",
      callout: "Steps 1–3 explore 1D spectral bias and noise ringing; Step 4 tackles geometric non-uniqueness on a 2-vane channel.",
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
      body: "Test this hypothesis: can more training time alone cure Plain ReLU spectral bias on the `x = 0.38` shock? Because a ReLU network's **Neural Tangent Kernel (`NTK`)** eigenvalues decay as `λ_k ~ k⁻²` (`e^{-λ_k t}` error decay), `k = 10` features converge roughly `100×` slower than `k = 1`. Drag the purple `probeX` line to inspect live `(x, y_true, ŷ)` values right at the cliff, and push **Adam Epochs** past `280` to see whether orange ReLU ever snaps sharp.",
      tryPrompt: "Raise Adam Epochs from 60 to 280+ and inspect live (x, y_true, ReLU) at x = 0.38.",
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
        prompt: "Train Plain ReLU past 280 epochs to verify low-frequency bias keeps smoothing the shock.",
        check: (_sim, params) => Number(params.trainEpochs ?? 60) >= 280,
        progressText: (sim, params) => {
          const r = ensureResult(sim, params);
          return `Epochs: ${Math.round(Number(params.trainEpochs ?? 60))}/280 · High-k MSE: ${r.relu.highKMse.toExponential(1)}`;
        }
      },
      takeaway: "Plain ReLU MLPs suffer NTK spectral bias, smoothing steep shocks even after hundreds of training epochs.",
      whyExplanation:
        "We trained a Plain ReLU coordinate MLP from 60 past 280 Adam epochs. Even with extra epochs, orange ReLU stayed smooth across `x = 0.38` because its NTK eigenvalues decay as `k⁻²`, starving high-wavenumber shock modes.",
      camera: { scale: 1.12, nx: 0.45, ny: 0.48 },
      formalization: {
        label: "Formalize: NTK Eigenvalue Decay",
        formula: "e^{-\\lambda_k t}, \\qquad \\lambda_k^{\\mathrm{ReLU}} \\sim k^{-2} \\;\\ll\\; \\lambda_k^{\\mathrm{RFF}}",
        note: "Under gradient flow, error in eigenmode $k$ decays at rate $\\lambda_k$ of the Neural Tangent Kernel [@tancik2020fourier].",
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
          body: "In Step 1, Plain ReLU stalled on the `x = 0.38` shock even after 280 epochs. **Random Fourier Features (`RFF`)** fix this by mapping `x` through a fixed random frequency matrix **`B`** drawn once and scaled by bandwidth knob **`σ`**: `[cos(2πσBx), sin(2πσBx)]`. Dragging the bottom **`σ` rail** sets the highest ripple frequency the MLP can easily fit; below, the **FFT Error Spectrum** splits `|ê_k|` across `k = 1..16` on a `log₁₀` scale.",
          callout: "Raise `σ` from `1.0` toward `5.5` and watch the blue `k ≥ 5` FFT bars plunge as RFF snaps onto the shock.",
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
      body: "In Step 1, plain ReLU blurred the `x = 0.38` shock even after 280 epochs. Here **Random Fourier Features (`RFF`)** lift `x` into sine/cosine waves scaled by **bandwidth `σ`**, which directly tunes the **Neural Tangent Kernel (`NTK`)** learning speed across wavenumbers `k = 1..16`. Drag the bottom **`σ` handle** from `1.0` past `4.0` (try `5.5` to `8.0`) to flatten learning speed and watch blue **`k ≥ 5` FFT error bars** plunge below orange ReLU as the blue curve snaps onto both the shock jump and trailing wake ripples.",
      tryPrompt: "Drag the σ handle along the bottom rail from 1.0 up to 5.5–8.0 and watch blue k ≥ 5 FFT bars drop.",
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
        prompt: "Raise σ ≥ 4.0 until RFF Test MSE drops below 0.015 and beats Plain ReLU on high-k modes.",
        check: (sim, params) => {
          const r = ensureResult(sim, params);
          return sim.rffSigma >= 4.0 && r.rff.testMse < 0.015 && r.rff.highKMse < r.relu.highKMse;
        },
        progressText: (sim, params) => {
          const r = ensureResult(sim, params);
          return `σ=${sim.rffSigma.toFixed(1)} · RFF MSE=${r.rff.testMse.toExponential(1)} (target < 1.5e-2)`;
        }
      },
      microCheck: {
        question:
          "How do Random Fourier Features $\\gamma(x) = [\\cos(2\\pi\\sigma B x), \\sin(2\\pi\\sigma B x)]$ overcome Plain ReLU spectral bias?",
        options: [
          "They map 1D coordinates onto high-frequency trigonometric harmonics, flattening the NTK spectrum up to bandwidth $\\sim \\sigma$",
          "They enforce $\\det J = 1$ in the hidden layer weights during Adam updates",
          "They replace backpropagation with an exact Thomas tridiagonal solve",
          "They downsample the training curve to keep only smooth low-frequency values"
        ],
        correctIndex: 0,
        hint: "Think about what happens to the Neural Tangent Kernel spectrum when inputs already oscillate at frequency scale σ.",
        explanation:
          "Random Fourier embeddings flatten the Neural Tangent Kernel eigenvalues across wavenumbers controlled by $\\sigma$, letting standard gradient descent fit sharp shocks and high-$k$ features."
      },
      takeaway: "Lifting coordinates via Random Fourier Features tunes NTK bandwidth directly through σ to resolve shocks.",
      whyExplanation:
        "We lifted `x` into Random Fourier Features and raised bandwidth `σ` from `1.0` to `4.0+`. Flattening the NTK spectrum across `k ≥ 5` dropped high-wavenumber error bars and snapped the blue curve onto both the shock and wake ripples.",
      camera: { scale: 1.04, nx: 0.50, ny: 0.54 },
      formalization: {
        label: "Formalize: Shift-Invariant Fourier NTK",
        formula:
          "\\gamma(x) = \\begin{bmatrix}\\cos(2\\pi \\sigma B x) \\\\ \\sin(2\\pi \\sigma B x)\\end{bmatrix}, \\qquad K_\\gamma(x, x') = \\frac{1}{m}\\sum_{j=1}^m \\cos\\!\\big(2\\pi \\sigma b_j (x - x')\\big)",
        note: "This stationary embedding yields an effective NTK bandwidth proportional to $\\sigma$ [@tancik2020fourier; @li2021fno].",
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
          body: "Step 2 showed higher `σ` resolves shocks, so why not crank `σ` to the maximum? Real **CAD** (computer-aided design) meshes carry small measurement/mesh **jitter `δ`**, shifting the 64 gray training dots slightly off the clean curve. **`Train MSE`** measures error on those noisy dots, while **`Test MSE`** measures error on dense clean unseen points along the true curve. When `σ` is too high, wild **Runge-Gibbs ringing** fits noise between dots (`Test MSE > Train MSE`), spiking **`Slope ||∇e||`** (average derivative mismatch `|dŷ/dx − dy/dx|`, vital for heat flux and wall shear stress!).",
          callout: "Watch the Inspector training curve and `Slope ||∇e||`: overfitting jitter drops Train MSE while Test MSE reverses higher.",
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
      body: "Step 2 showed moderate `σ` captures shocks, so test what breaks when bandwidth gets too wide under noise. With **CAD sample jitter `δ = 0.06`** shifting the 64 gray training dots off truth, push **`σ` ≥ 14** to trigger **Runge-Gibbs ringing**: rapid wiggles fit noise between dots, pushing **`Train MSE`** lower while clean **`Test MSE`** diverges upward above `Train MSE` (see Live Inspector). Those steep false wiggles also spike **Sobolev slope error `||∇e||`**, ruining derived heat fluxes and wall shear stresses.",
      tryPrompt: "Push σ ≥ 14 under CAD Jitter δ ≥ 0.05 to trigger jitter ringing, then inspect the slope error.",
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
        prompt: "Push σ ≥ 14 with CAD Jitter δ ≥ 0.05 to trigger jitter ringing (Test MSE > Train MSE).",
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
          return `σ=${sim.rffSigma.toFixed(1)}/14 · ||∇e||=${r.rff.sobolevGradErr.toFixed(1)} · Test/Train=${(r.rff.testMse / Math.max(1e-6, r.rff.trainMse)).toFixed(2)}×`;
        }
      },
      microCheck: {
        question:
          "Why does raising $\\sigma$ from 5.5 to 16 hurt generalization when CAD sample jitter $\\delta > 0$ is present?",
        options: [
          "High-frequency basis modes overfit point-to-point jitter between samples, spiking test MSE and derivative error",
          "High $\\sigma$ clamps all ReLU activations to zero everywhere on $[0, 1]$",
          "CAD jitter deletes the $x=0.38$ shock from the true PDE solution",
          "Higher $\\sigma$ disables Adam momentum updates on the output layer"
        ],
        correctIndex: 0,
        hint: "Watch the noisy gray sample dots: an overly wide Fourier basis wiggles wildly between adjacent points.",
        explanation:
          "Excessive bandwidth lets the MLP interpolate sample jitter between training nodes, inflating Sobolev derivative residuals and clean test error even while training loss drops."
      },
      takeaway: "Over-tuned Fourier bandwidth σ under CAD jitter causes overfitting ringing, inflating derivative error between samples.",
      whyExplanation:
        "We tested high RFF bandwidth `σ ≥ 14` on jittered CAD samples (`δ = 0.06`). Fitting noise between adjacent dots drove `Train MSE` down while reversing clean `Test MSE > Train MSE` and spiking Sobolev slope error `||∇e||`, showing why surrogates pair moderate `σ` with derivative regularization.",
      camera: { scale: 1.06, nx: 0.48, ny: 0.52 },
      formalization: {
        label: "Formalize: Sobolev Derivative Regularization",
        formula:
          "\\mathcal{L}_{\\mathrm{Sobolev}}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\Big(\\|\\hat{y}_i - y_i\\|_2^2 + \\lambda_{\\nabla}\\|\\nabla_x \\hat{y}_i - \\nabla_x y_i\\|_2^2\\Big)",
        note: "Penalizing derivative residuals [@czarnecki2017] or truncating high-$k$ FNO modes [@li2021fno] suppresses ringing.",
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
          title: "Meet the 2-Vane Channel: Pressure P₊ vs. Suction P₋",
          body: "Steps 1 to 3 fixed 1D frequency resolution. Now switch to a 2D fluid channel between two curved turbine blades (controlled by blade bend **camber `κ`** and chord position **`x_c`** from `0` nose to `1` tail). Incoming flow enters left-to-right: the upper orange wall feels positive pressure (**`Cp > 0`**, dimensionless pressure coefficient **`P₊`**), while the lower blue wall feels negative suction (**`Cp < 0`**, **`P₋`**). Local feature **`sdf`** measures only shortest distance to the nearest wall, with no sign telling which face it sits on.",
          callout: "Orange `P₊` has positive pressure (`Cp > 0`); blue `P₋` has negative suction (`Cp < 0`), yet both sit at equal wall distance `sdf`.",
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
          title: "Why Identical (x, y, sdf) Forces Collapse (and Normals n_Γ Fix It)",
          body: "Why can't even infinite Fourier bandwidth `σ` separate `P₊` from `P₋` here? Because a deterministic function can return only **one** output for a given input tuple! Since opposite points across the symmetric channel feed identical `(x, y, sdf)` values, a local MLP outputs their average for both faces. Supplying **outward surface normals `n_Γ`** (unit arrows perpendicular to each blade wall into the flow, drawn when Geo Conditioning is ON) plus global shape tokens (**GeoTransolver**) restores a unique one-to-one mapping.",
          callout: "Toggle Global Geo / Normal Cond. ON to draw outward normals `n_Γ` and separate `P₊` from `P₋` across the whole blade chord.",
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
      body: "In this symmetric 2-vane channel, upper orange pressure (**`P₊`**, `Cp > 0`) and lower blue suction (**`P₋`**, `Cp < 0`) share the exact same local `(x, y, sdf)` inputs, causing **identical-input collapse** where a local MLP outputs one averaged value for both walls. Drag chord probe **`x_c`** (`0` nose to `1` tail) to verify that collision spans the whole blade. Then toggle **Global Geo / Normal Cond.** ON to inject **outward surface normals `n_Γ`** (green arrows) plus global camber context, dropping `2-Vane Cp Err` below `0.05`.",
      tryPrompt: "Drag x_c along the 2-vane channel and toggle Global Geo / Normal Cond. on.",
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
        prompt: "Enable Global Geo / Normal Cond. to break symmetry and drop 2-Vane Cp Err below 0.05.",
        check: (sim, params) =>
          Boolean(params.useGeoConditioning) && ensureResult(sim, params).vane.geoMlpError < 0.05,
        progressText: (sim, params) => {
          const v = ensureResult(sim, params).vane;
          const err = params.useGeoConditioning ? v.geoMlpError : v.localMlpError;
          return `${params.useGeoConditioning ? "Geo + Normal ON" : "Local-Only Collapse"} · Cp Err: ${err.toFixed(3)}`;
        }
      },
      takeaway: "Identical local (x, y, sdf) inputs collapse pressure and suction faces unless global geometry or normals break symmetry.",
      whyExplanation:
        "We evaluated a local `(x, y, sdf)` MLP vs. geometry-conditioned prediction along the 2-vane channel. Turning on outward surface normals `n_Γ` and global camber context broke the input collision between upper pressure `P₊` and lower suction `P₋`, slashing `2-Vane Cp Err` below `0.05`.",
      camera: { scale: 1.10, nx: 0.50, ny: 0.50 },
      formalization: {
        label: "Formalize: Geometry-Conditioned Neural Operators",
        formula:
          "\\hat{C}_p(\\mathbf{x}) = \\Phi_{\\theta}\\!\\big(\\gamma(\\mathbf{x}),\\; \\mathrm{sdf}(\\mathbf{x}),\\; \\mathbf{n}_\\Gamma,\\; \\mathbf{z}_{\\mathrm{global}}\\big) \\;\\not\\equiv\\; \\mathrm{MLP}(x, y, \\mathrm{sdf})",
        note: "Injecting surface normals $\\mathbf{n}_\\Gamma$ and global geometry tokens $\\mathbf{z}_{\\mathrm{global}}$ [@geotransolver2025] restores uniqueness.",
        citations: ["geotransolver2025"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab06-q1-spectral-bias",
      title: "Diagnosing NTK Spectral Bias",
      question:
        "What does spectral bias mean for a plain ReLU coordinate MLP fitting a sharp pressure shock?",
      options: [
        "It refuses to lower training error on flat horizontal regions of the domain",
        "Its NTK eigenvalues decay rapidly with wavenumber k, so broad smooth shapes converge fast while steep high-k jumps lag behind",
        "It learns high-frequency noise first and completely ignores low-frequency slopes",
        "It requires periodic boundary conditions before Adam updates can execute"
      ],
      correctIndex: 1,
      hint: "Inspect the orange FFT bars: compare error height at k = 1 versus k = 12 to 16.",
      explanation:
        "Under gradient flow, each mode decays as exp(−λ_k t). For plain ReLU networks, λ_k drops roughly like k⁻², making smooth low-frequency shapes converge orders of magnitude faster than steep discontinuities.",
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
        "Why do physics surrogates track Sobolev gradient error ||∇e|| alongside ordinary MSE on value predictions?",
      options: [
        "Ordinary MSE ignores every point located inside x ∈ [0.25, 0.75]",
        "Sobolev error automatically eliminates CAD sample jitter without changing training",
        "A wiggly curve can sit close to noisy sample dots (low MSE) while having wildly wrong slopes and derived fluxes/stresses",
        "Sobolev error converts 2D geometries into 1D straight lines"
      ],
      correctIndex: 2,
      hint: "Think about high-σ ringing between gray sample dots: value error at the dots stays tiny, while steep wiggles wreck derivatives.",
      explanation:
        "Physical quantities such as heat flux, wall shear stress, and velocity depend on spatial derivatives of the predicted field. Sobolev loss penalizes derivative error ||∇ŷ − ∇y||², catching high-frequency ringing that ordinary pointwise MSE misses.",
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
        "You have a CAD mesh with measurable sample jitter δ = 0.06 and need to pick RFF bandwidth σ. Which symptom signals σ is set too high?",
      options: [
        "Both training MSE and test MSE stay identical and smooth at x = 0.38",
        "Plain ReLU begins beating RFF at k = 1 only",
        "All high-k FFT bars shrink monotonically down to 10⁻⁶",
        "Training MSE drops very low while clean Test MSE rises above Train MSE and ||∇e|| spikes"
      ],
      correctIndex: 3,
      hint: "Compare clean Test MSE against noisy Train MSE during the high-σ jitter ringing trap.",
      explanation:
        "Overfitting noise between jittered CAD samples drives training loss down while pushing unseen test error higher than training error (generalization gap reversal) and inflating slope error ||∇e||. Moderate σ captures true shocks without fitting sample noise.",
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
        "In the symmetric 2-vane channel, why does raising Fourier bandwidth σ from 5.5 to 16 still fail to separate the orange pressure face P₊ from the blue suction face P₋?",
      options: [
        "Both faces share identical local (x, y, sdf) input values, and a deterministic function cannot output two different pressures for the exact same input",
        "Fourier features only work for positive pressure values and clamp negative suction to zero",
        "The signed distance function sdf becomes infinite along curved turbine blades",
        "Camber κ = 0.16 removes all aerodynamic pressure differences between blades"
      ],
      correctIndex: 0,
      hint: "Remember a mathematical function f(input) can only return one output per unique input vector.",
      explanation:
        "If two points with opposite physical pressures feed identical local coordinates and wall distances into an MLP, the best MSE compromise is their average regardless of network width or Fourier frequency. Adding outward surface normals n_Γ and global geometry context restores a unique one-to-one mapping.",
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
        "What extra information does an outward surface normal vector n_Γ provide beyond a scalar signed distance sdf(x)?",
      options: [
        "It replaces the PDE viscosity parameter inside the fluid solver",
        "It forces every curved blade to behave like a flat horizontal plate",
        "It identifies which side and orientation the surface faces relative to incoming flow, separating pressure from suction faces",
        "It lowers the total number of Adam training epochs by exactly half"
      ],
      correctIndex: 2,
      hint: "Think about two opposite points both sitting at distance sdf = 0.02 from a curved wall.",
      explanation:
        "Scalar sdf(x) tells you only how far a point sits from the nearest boundary, not which way the wall points into the flow. Supplying the unit surface normal n_Γ alongside global geometry tokens lets architectures like GeoTransolver distinguish windward pressure faces from leeward suction faces.",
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
      id: "ntk-fourier-theory",
      title: "Neural Tangent Kernel & Fourier Feature Bandwidth",
      category: "theory",
      markdown:
        "Under gradient flow, training error in eigenmode $k$ decays as $e^{-\\lambda_k t}$ where $\\lambda_k$ are eigenvalues of the NTK $K(x, x')$ [@tancik2020fourier]. A ReLU MLP on raw $x$ gives $\\lambda_k \\sim k^{-2}$, stalling on shocks; Fourier embeddings yield a tunable Gaussian/Bessel kernel $K_\\sigma(x - x')$ whose bandwidth scales directly with $\\sigma$.",
      formula:
        "\\gamma(x) = \\begin{bmatrix}\\cos(2\\pi \\sigma B x) \\\\ \\sin(2\\pi \\sigma B x)\\end{bmatrix}, \\qquad K_\\gamma(x, x') = \\frac{1}{m}\\sum_{j=1}^m \\cos\\!\\big(2\\pi \\sigma b_j (x - x')\\big)",
      citations: ["tancik2020fourier", "li2021fno"]
    },
    {
      id: "sobolev-regularization",
      title: "Sobolev Training & Derivative Regularization Against Ringing",
      category: "architecture",
      markdown:
        "When high-$\\sigma$ Fourier features encounter sample jitter $\\delta > 0$, unconstrained MLPs fit spurious oscillations between sample points. **Sobolev training** [@czarnecki2017] penalizes derivative residuals $\\|\\nabla_x \\hat{f} - \\nabla_x f\\|_2^2$ (or spectral tail decay as in FNO mode truncation [@li2021fno]) to suppress ringing while preserving true shocks.",
      formula:
        "\\mathcal{L}_{\\mathrm{Sobolev}}(\\theta) = \\frac{1}{N}\\sum_{i=1}^N \\Big(\\|\\hat{y}_i - y_i\\|_2^2 + \\lambda_{\\nabla}\\|\\nabla_x \\hat{y}_i - \\nabla_x y_i\\|_2^2\\Big)",
      citations: ["czarnecki2017", "li2021fno"]
    },
    {
      id: "geotransolver-conditioning",
      title: "Breaking Local Coordinate Non-Uniqueness in Neural CFD",
      category: "systems",
      markdown:
        "In multi-vane cascades or external aero, local features $(x, y, \\mathrm{sdf})$ collide across symmetric channels or opposing camber faces. **GeoTransolver** [@geotransolver2025] injects global multi-scale geometry tokens and surface normals across physics-attention slices so pressure and suction faces stay uniquely separable.",
      formula:
        "\\hat{C}_p(\\mathbf{x}) = \\Phi_{\\theta}\\!\\big(\\gamma(\\mathbf{x}),\\; \\mathrm{sdf}(\\mathbf{x}),\\; \\mathbf{n}_\\Gamma,\\; \\mathbf{z}_{\\mathrm{global}}\\big) \\;\\not\\equiv\\; \\mathrm{MLP}(x, y, \\mathrm{sdf})",
      citations: ["geotransolver2025"]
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
