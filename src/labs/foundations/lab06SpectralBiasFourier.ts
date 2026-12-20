import React from "react";
import {
  PALETTE,
  clamp,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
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
  topPlot: { x: number; y: number; w: number; h: number; yMin: number; yMax: number };
  botLeftFrame: { x: number; y: number; w: number; h: number };
  fftPlot: { x: number; y: number; w: number; h: number };
  sigmaRail: { x: number; y: number; w: number };
  botRightFrame: { x: number; y: number; w: number; h: number };
  vanePlot: { x: number; y: number; w: number; h: number; yMin: number; yMax: number };
}

function getLayerFlags(state: { mode?: "guided" | "sandbox"; visibleLayers?: string[] }): LayerFlags {
  return {
    curve: hasLayer(state, "curve"),
    fft: hasLayer(state, "fft"),
    vane: hasLayer(state, "vane")
  };
}

function computeLayout(safe: SafeRect, layers: LayerFlags): Lab06Layout {
  const pad = 16;
  const x0 = safe.x + pad;
  const y0 = safe.y + pad;
  const w = Math.max(220, safe.w - pad * 2);
  const h = Math.max(180, safe.h - pad * 2);
  const gap = 12;

  const onlyCurve = layers.curve && !layers.fft && !layers.vane;
  const curveAndFft = layers.curve && layers.fft && !layers.vane;
  const onlyVane = !layers.curve && !layers.fft && layers.vane;
  const stackThree = layers.curve && layers.fft && layers.vane && (safe.w < 560 || safe.w < safe.h * 0.95);

  // Full-width top curve when alone
  const topH = onlyCurve
    ? h
    : stackThree
    ? Math.max(104, Math.round((h - gap * 2) * 0.38))
    : curveAndFft
    ? Math.round((h - gap) * 0.56)
    : Math.round((h - gap) * 0.52);
  const botH = stackThree
    ? Math.max(88, Math.round((h - topH - gap * 2) * 0.5))
    : Math.max(120, h - topH - gap);

  const topFrame = { x: x0, y: y0, w, h: topH };
  const topPlot = {
    x: topFrame.x + 44,
    y: topFrame.y + 44,
    w: Math.max(100, topFrame.w - 60),
    h: Math.max(48, topFrame.h - 68),
    yMin: -1.35,
    yMax: 1.35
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
    ? { x: x0, y: botY + botH + gap, w, h: Math.max(84, h - topH - botH - gap * 2) }
    : { x: x0 + leftW + gap, y: botY, w: rightW, h: botH };

  const fftPlot = {
    x: botLeftFrame.x + 42,
    y: botLeftFrame.y + 44,
    w: Math.max(90, botLeftFrame.w - 58),
    h: Math.max(44, botLeftFrame.h - 98)
  };
  const sigmaRail = {
    x: fftPlot.x + 30,
    y: botLeftFrame.y + botLeftFrame.h - 20,
    w: Math.max(60, fftPlot.w - 42)
  };

  const vanePlot = {
    x: botRightFrame.x + (onlyVane ? 28 : 20),
    y: botRightFrame.y + (onlyVane ? 50 : 44),
    w: Math.max(90, botRightFrame.w - (onlyVane ? 56 : 36)),
    h: Math.max(60, botRightFrame.h - (onlyVane ? 114 : 84)),
    yMin: -0.45,
    yMax: 0.45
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
  const t = (clamp(y, p.yMin, p.yMax) - p.yMin) / (p.yMax - p.yMin);
  return p.y + (1 - t) * p.h;
}

function buildHandles(safe: SafeRect, state: LabRenderState<Lab06Sim>): DragHandle[] {
  const layers = getLayerFlags(state);
  state.sim.activeLayers = layers;
  const layout = computeLayout(safe, layers);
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
  const lMax = Math.max(0.5, ...reluLogs, ...rffLogs);
  const lMin = Math.min(-4.2, ...reluLogs, ...rffLogs);

  const toPath = (arr: number[]) => {
    const stride = Math.max(1, Math.floor(arr.length / 48));
    const pts: string[] = [];
    for (let i = 0; i < arr.length; i += stride) {
      const px = padL + (i / Math.max(1, arr.length - 1)) * pw;
      const t = clamp((arr[i] - lMin) / (lMax - lMin), 0, 1);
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
      h("rect", {
        x: padL,
        y: padT,
        width: pw,
        height: ph,
        rx: 4,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h("path", { d: toPath(reluLogs), fill: "none", stroke: PALETTE.orange, strokeWidth: 2 }),
      h("path", { d: toPath(rffLogs), fill: "none", stroke: PALETTE.blue, strokeWidth: 2.2 }),
      h("text", { x: padL - 4, y: padT + 8, textAnchor: "end", fontSize: 8, fill: PALETTE.mute }, lMax.toFixed(0)),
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
      title: "Fitting a Sharp Shock With a Coordinate Neural Network",
      body: "On this graph, the horizontal axis `x ∈ [0, 1]` runs along a 1D shock tube and the vertical axis `y(x)` shows a physical profile such as pressure. The dashed black curve is the true flow: nearly flat, jumping sharply at `x = 0.38` (like a supersonic pressure shock or thin boundary layer), then rippling smoothly (a wake). The 64 gray dots are sample measurements, and a live browser-trained coordinate MLP learns to map each position `x` to predicted value `ŷ(x)` using Adam gradient descent.",
      callout: "Orange Plain ReLU learns the broad overall slope quickly, yet glides right across the sharp x = 0.38 shock.",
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
      hudIndices: [],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.44, ny: 0.48 }
    },
    {
      id: "intro-2-spectral-bias",
      kicker: "Frequency Bias",
      title: "Spectral Bias and the FFT Error Spectrum",
      body: "Why does a standard ReLU network blur cliffs even after hundreds of training epochs? Under gradient descent, its Neural Tangent Kernel (NTK) acts like a smoothing filter whose learning speeds decay rapidly with frequency (mode k learns at rate ~ k⁻²). The bottom chart uses a Fast Fourier Transform (FFT) to split prediction error |ê_k| by spatial wavenumber: slow broad curves on the left (k = 1) vs sharp rapid jumps on the right (k = 16), plotted on a log scale from 10⁻⁴ to 10⁻¹.",
      callout: "Tall orange bars on the right side of the FFT chart prove plain ReLU struggles specifically with steep high-k features.",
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
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-3-rff-ringing",
      kicker: "Bandwidth Tradeoff",
      title: "Fourier Features vs the Jitter Ringing Trap",
      body: "Random Fourier Features (RFF) cure spectral bias by mapping each position `x` onto sine and cosine waves scaled by bandwidth `σ`: `[cos(2πσBx), sin(2πσBx)]`. At moderate `σ ≈ 5.5`, the blue curve snaps crisply onto the shock. However, real engineering geometries from CAD (computer-aided design) contain slight sample noise or jitter `δ` shown as gray dots. Push `σ` too high under jitter and the curve wiggles wildly between dots (**neural overfitting / Runge-Gibbs ringing**, never real physical pressure ripples!), spiking Sobolev slope error `||∇e||`.",
      callout: "Excessive σ fits noise between gray sample dots, causing clean test error and derivative error ||∇e|| to spike.",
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
      camera: { scale: 1.06, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-4-vane",
      kicker: "Geometry Conditioning",
      title: "Why Two Symmetric Blade Faces Confuse Local Inputs",
      body: "A second failure mode hits even when frequency resolution is perfect. Picture fluid flowing through a channel between two curved turbine vanes. The upper orange face experiences high pressure (positive pressure coefficient Cp > 0, labeled P₊), while the lower blue face experiences low suction (Cp < 0, labeled P₋). If a network only sees local (x, y, sdf) where sdf is shortest distance to the wall, both faces send nearly identical inputs, forcing one wrong compromised prediction until global geometry and surface normals break the tie.",
      callout: "Without outward surface normals and global shape context, a local MLP averages opposite loads into one bad value.",
      presetPatch: {
        archView: "both",
        rffSigma: 5.5,
        cadJitter: 0.0,
        trainEpochs: 240,
        vaneCamber: 0.16,
        useGeoConditioning: false
      },
      visibleLayers: ["vane"],
      focusHandles: [],
      hudIndices: [4],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.50, ny: 0.50 }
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
      body: "In our intro, we set up a 1D physical profile on x ∈ [0, 1] with a sudden cliff at x = 0.38 followed by small wake ripples. Spectral bias means gradient descent learns smooth low-frequency shapes quickly while high-frequency jumps lag far behind, because a ReLU network's Neural Tangent Kernel eigenvalues decay rapidly with wavenumber k (λ_k ~ k⁻²). Train past 280 Adam Epochs (full passes over all 64 sample points) and inspect whether Plain ReLU ever sharpens the orange cliff.",
      tryPrompt: "Raise Adam Epochs from 60 to 300+ to check whether plain ReLU ever sharpens the x=0.38 shock.",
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
      hudIndices: [0, 2, 3],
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
        "Training past 280 epochs still left the orange ReLU curve gliding smoothly across the steep shock instead of sharpening it. Because a ReLU network's Neural Tangent Kernel eigenvalues decay rapidly with frequency (λ_k ~ k⁻²), gradient descent fits broad trends quickly and stalls on sharp physical discontinuities.",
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
      body: "Step 1 showed that raw position x stalls a ReLU MLP on steep discontinuities. Random Fourier Features (RFF) fix this by lifting x into sine and cosine waves scaled by bandwidth σ: [cos(2πσBx), sin(2πσBx)], letting gradient descent fit steep modes directly. Below the curve, the FFT Error Spectrum splits squared error by spatial wavenumber from broad curves (k = 1) to fine ripples (k = 16). Drag the σ handle rightward past 4.0 and watch blue high-k error bars plunge.",
      tryPrompt: "Drag the σ handle along the bottom rail from 1.0 up to 5.5–8.0 and watch high-k FFT bars drop.",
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
        "Raising Fourier bandwidth σ broadened the network's kernel spectrum so high-wavenumber error bars dropped and the blue curve snapped onto the shock and wake ripples. This trigonometric input mapping is a foundational building block for neural PDE surrogates and implicit 3D geometry fields.",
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
      body: "Step 2 proved higher Fourier bandwidth σ sharpens shocks, so why not crank σ to the maximum? Real engineering meshes exported from CAD (computer-aided design) carry small sample jitter δ, plotted here as gray training dots shifted slightly off the true curve. With overly high σ, the network wiggles wildly between adjacent dots (a purely neural overfitting / Runge-Gibbs ringing artifact, not real physical ripples): training MSE stays tiny while unseen Test MSE and Sobolev slope error ||∇e|| explode. Push σ ≥ 14 to see ringing firsthand.",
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
        "Cranking Fourier bandwidth too high on noisy CAD coordinates let the network memorize point-to-point jitter, sending clean test error and spatial derivative error ||∇e|| soaring even when training loss looked tiny. Production PDE surrogates therefore pair moderate bandwidth or spectral mode truncation with Sobolev derivative regularization.",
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
          id: "bridge-local-to-global",
          kicker: "Concept Bridge",
          title: "Beyond Bandwidth: When Identical Inputs Break Any MLP",
          body: "Steps 1 to 3 focused on 1D frequency resolution: resolving sharp shocks without ringing on noisy CAD points. Step 4 reveals a completely different failure mode called non-uniqueness. Picture two curved turbine vanes forming a channel, where camber κ controls how strongly each blade bends and x_c marks chord position along the blade (0 = nose, 1 = tail). The orange pressure face (P₊, high pressure coefficient Cp > 0) and blue suction face (P₋, low Cp < 0) share identical local (x, y, sdf) inputs where sdf is distance to the wall. No Fourier frequency can separate identical inputs; the network needs surface normals n_Γ and global shape context.",
          callout: "When two opposite faces feed the same (x, y, sdf) tuple, a local-only MLP is forced to predict one bad compromise for both.",
          presetPatch: {
            archView: "both",
            rffSigma: 5.5,
            cadJitter: 0.0,
            trainEpochs: 240,
            vaneCamber: 0.16,
            useGeoConditioning: false
          },
          visibleLayers: ["vane"],
          focusHandles: [],
          hudIndices: [4],
          autoPlay: false,
          camera: { scale: 1.10, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Drag the probe chord handle x_c along the curved 2-vane channel and read both live badges: orange P₊ wants positive pressure Cp, while blue P₋ wants negative suction Cp. With Global Geo / Normal Conditioning turned OFF, the local-only MLP outputs the exact same compromised number for both faces. Toggle it ON to supply outward surface normal vectors n_Γ and global geometry context so both pressure profiles snap cleanly to their true curves.",
      tryPrompt: "Drag x_c along the 2-vane channel and toggle Global Geo / Normal Conditioning on.",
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
        prompt: "Enable Global Geo / Normal Conditioning to break symmetry and drop 2-Vane Cp error below 0.05.",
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
        "Turning on global geometry and normal conditioning gave the network the directional context needed to distinguish the upper pressure face from the lower suction face, slashing pressure error immediately. Even infinite Fourier bandwidth cannot fix an ill-posed mapping where two distinct physical states share identical local inputs.",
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
        label: "High-k MSE (≥5)",
        value: `${res.rff.highKMse.toExponential(1)} vs ${res.relu.highKMse.toExponential(1)}`,
        tone: res.rff.highKMse < res.relu.highKMse ? "green" : "amber"
      },
      {
        label: "Sobolev ||∇e||",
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
    const layout = computeLayout(ctx.safe, sim.activeLayers);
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
    const layout = computeLayout(safe, layers);

    // 1. Top / Full Panel: 1D Shock + Wake Fitting
    if (layers.curve) {
      drawPanelFrame(
        ctx,
        layout.topFrame.x,
        layout.topFrame.y,
        layout.topFrame.w,
        layout.topFrame.h,
        view === "relu"
          ? "Plain ReLU Coordinate MLP: Boundary-Layer Shock & Wake (N=64 Adam)"
          : "Live 24-Unit Coordinate MLP: Boundary-Layer Shock & Wake Fitting (N=64 Adam)",
        view === "relu"
          ? `Epochs=${Math.round(Number(state.params.trainEpochs ?? 240))} · ReLU Test MSE=${res.relu.testMse.toExponential(1)}`
          : `σ=${state.sim.rffSigma.toFixed(1)} · δ_jitter=${cadJitter.toFixed(2)} · RFF/ReLU=${(res.rff.testMse / Math.max(1e-7, res.relu.testMse)).toFixed(2)}×`,
        PALETTE.blue
      );

      const tp = layout.topPlot;
      drawRoundedBox(ctx, tp.x, tp.y, tp.w, tp.h, 8, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      ctx.save();
      ctx.font = '500 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const yTick of [-1, 0, 1]) {
        ctx.fillText(yTick.toFixed(0), tp.x - 6, mapTopY(tp, yTick));
      }
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const xTick of [0, 0.25, 0.5, 0.75, 1.0]) {
        ctx.fillText(xTick.toFixed(2), mapTopX(tp, xTick), tp.y + tp.h + 4);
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
        ctx.moveTo(shockX, tp.y + 24);
        ctx.lineTo(shockX, tp.y + tp.h - 14);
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

      // Legend pills spaced cleanly inside topPlot
      const lx = tp.x + tp.w - 8;
      if (tp.w < 320) {
        drawPillLabel(ctx, "── Exact", lx, tp.y + 11, {
          color: PALETTE.ink,
          align: "right"
        });
        if (view === "relu" || view === "both") {
          drawPillLabel(ctx, "── ReLU", lx, tp.y + 30, {
            color: PALETTE.orange,
            border: PALETTE.orange + "66",
            align: "right"
          });
        }
        if (view !== "relu") {
          drawPillLabel(ctx, `── RFF σ=${state.sim.rffSigma.toFixed(1)}`, lx, tp.y + (view === "both" ? 49 : 30), {
            color: PALETTE.blue,
            border: PALETTE.blue + "66",
            align: "right"
          });
        }
      } else if (view === "relu") {
        drawPillLabel(ctx, "── Exact Shock+Wake", lx - 96, tp.y + 13, {
          color: PALETTE.ink,
          align: "right"
        });
        drawPillLabel(ctx, "── Plain ReLU", lx, tp.y + 13, {
          color: PALETTE.orange,
          border: PALETTE.orange + "66",
          align: "right"
        });
      } else {
        drawPillLabel(ctx, "── Exact Shock", lx - 196, tp.y + 13, {
          color: PALETTE.ink,
          align: "right"
        });
        if (view === "both") {
          drawPillLabel(ctx, "── Plain ReLU", lx - 102, tp.y + 13, {
            color: PALETTE.orange,
            border: PALETTE.orange + "66",
            align: "right"
          });
        }
        drawPillLabel(ctx, `── RFF (σ=${state.sim.rffSigma.toFixed(1)})`, lx, tp.y + 13, {
          color: PALETTE.blue,
          border: PALETTE.blue + "66",
          align: "right"
        });
      }
    }

    // 2. FFT Wavenumber Error Spectrum + Sigma Rail
    if (layers.fft) {
      const testRatio = res.rff.testMse / Math.max(1e-6, res.rff.trainMse);
      const ringing = cadJitter > 0.015 && state.sim.rffSigma > 11 && testRatio > 1.3;

      drawPanelFrame(
        ctx,
        layout.botLeftFrame.x,
        layout.botLeftFrame.y,
        layout.botLeftFrame.w,
        layout.botLeftFrame.h,
        "FFT Error Spectrum |ê_k| (k = 1..16)",
        ringing
          ? `Jitter Ringing! ||∇e||=${res.rff.sobolevGradErr.toFixed(1)}`
          : "NTK Spectral Bias (Orange) vs RFF Bandwidth (Blue)",
        ringing ? PALETTE.red : PALETTE.orange
      );
      const fp = layout.fftPlot;
      drawRoundedBox(ctx, fp.x, fp.y, fp.w, fp.h, 6, {
        fill: "#f8fafc",
        stroke: PALETTE.line
      });

      const nBars = 16;
      const gW = fp.w / nBars;
      const bW = Math.max(3, gW * 0.34);
      const logBot = -4.2;
      const logTop = -0.3;
      const barH = (v: number) => {
        const lv = Math.log10(Math.max(1e-4, v));
        return clamp((lv - logBot) / (logTop - logBot), 0.03, 1) * (fp.h - 6);
      };

      for (let k = 0; k < nBars; k++) {
        const gx = fp.x + k * gW + gW * 0.14;
        const hRelu = barH(res.relu.errSpectrum[k]);
        const hRff = barH(res.rff.errSpectrum[k]);
        ctx.fillStyle = PALETTE.orange;
        ctx.fillRect(gx, fp.y + fp.h - hRelu, bW, hRelu);
        ctx.fillStyle = PALETTE.blue;
        ctx.fillRect(gx + bW + 1.5, fp.y + fp.h - hRff, bW, hRff);
      }

      ctx.save();
      ctx.font = '500 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("10⁻¹", fp.x - 4, fp.y + 10);
      ctx.fillText("10⁻⁴", fp.x - 4, fp.y + fp.h - 4);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const kt of [1, 4, 8, 12, 16]) {
        ctx.fillText(`k=${kt}`, fp.x + (kt - 0.5) * gW, fp.y + fp.h + 4);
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
          ? "2-Vane Channel Non-Uniqueness: Identical (x, y, sdf) vs Global Geometry Conditioning"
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

      const pPlus = { x: mapVaneX(vp, vane.probeX), y: mapVaneY(vp, 0.1) };
      const pMinus = { x: mapVaneX(vp, vane.probeX), y: mapVaneY(vp, -0.1) };
      ctx.strokeStyle = PALETTE.mute;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(pPlus.x, pPlus.y);
      ctx.lineTo(pMinus.x, pMinus.y);
      ctx.stroke();
      ctx.setLineDash([]);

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
        const labelX = clamp(pPlus.x + 14, vp.x + 12, vp.x + vp.w - 190);
        drawPillLabel(
          ctx,
          `P₊ Pressure: True +${vane.cpPressureTrue.toFixed(2)} · Pred ${predP >= 0 ? "+" : ""}${predP.toFixed(2)}`,
          labelX,
          pPlus.y - 16,
          { align: "left", color: PALETTE.orange, border: `${PALETTE.orange}66` }
        );
        drawPillLabel(
          ctx,
          `P₋ Suction: True ${vane.cpSuctionTrue.toFixed(2)} · Pred ${predS >= 0 ? "+" : ""}${predS.toFixed(2)}`,
          labelX,
          pMinus.y + 18,
          { align: "left", color: PALETTE.blue, border: `${PALETTE.blue}66` }
        );
      }
      ctx.restore();

      const summaryText = useGeo
        ? `Geo+Normal Pred: +${vane.cpGeoPressurePred.toFixed(2)} / ${vane.cpGeoSuctionPred.toFixed(2)} (err=${vane.geoMlpError.toFixed(3)})`
        : `Local MLP(x,y,sdf) → ${vane.cpMlpLocalOnly.toFixed(2)} for BOTH! (err=${vane.localMlpError.toFixed(3)})`;
      drawPillLabel(
        ctx,
        summaryText,
        vp.x + vp.w * 0.5,
        layout.botRightFrame.y + layout.botRightFrame.h - (isFullVane ? 24 : 16),
        {
          color: useGeo ? PALETTE.green : PALETTE.red,
          border: (useGeo ? PALETTE.green : PALETTE.red) + "66",
          font: '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        }
      );
    }

    // Handles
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
      drawDragHandle(ctx, h, {
        accent: focused ? accent : PALETTE.mute,
        hovered: state.hoveredHandle === h.id,
        active: state.activeHandle === h.id
      });
    }
  },
  Inspector: Lab06Inspector
};
