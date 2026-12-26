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
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  lerp
} from "../../components/canvasPrimitives";
import {
  computeConservativeState,
  computeNutVsRoeProfile,
  computeRankineHugoniot,
  computeYPlusMetrics,
  lawOfTheWallUPlus,
  solveQuasi1DNozzle
} from "../../sim/cfd";

interface BoxRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface MachYPlusSim {
  emitterNx: number; // [0.16..0.84] inside passage
  emitterNy: number; // [0.22..0.78] inside passage
  wakeMarkerNx: number; // [0.30..0.86] in wake pane
  wakeMarkerNy: number; // [0.25..0.75]
  yLogOverride: number | null; // synced when dragging first-cell handle
  camberOverride: number | null; // synced when dragging throat camber handle
  lastParamYLog: number;
  lastParamCamber: number;
  pulsePhase: number;
  _yplusGridBox?: BoxRect;
  _yplusWakeBox?: BoxRect | null;
}

function getEffectiveCamber(sim: MachYPlusSim, params: LabParams): number {
  const p = Number(params.camber ?? 0.32);
  if (Math.abs(p - sim.lastParamCamber) > 1e-6) {
    sim.camberOverride = null;
    sim.lastParamCamber = p;
  }
  return clamp(sim.camberOverride ?? p, 0.08, 0.38);
}

function getEffectiveYMicrons(sim: MachYPlusSim, params: LabParams): number {
  const p = Number(params.yLog ?? 0.0);
  if (Math.abs(p - sim.lastParamYLog) > 1e-6) {
    sim.yLogOverride = null;
    sim.lastParamYLog = p;
  }
  const yLog = clamp(sim.yLogOverride ?? p, -0.3, 3.4);
  return Math.pow(10, yLog);
}

function getReynolds(params: LabParams): number {
  const exp = clamp(Number(params.reynoldsExp ?? 6.3), 4.0, 7.2);
  return Math.pow(10, exp);
}

/** Shared probe conservative state (angleRad = 0, clamped probeNx) for Inspector and Canvas. */
function getProbeConservativeState(
  nozzle: ReturnType<typeof solveQuasi1DNozzle>,
  emitterNx: number
) {
  const probeNx = clamp(emitterNx, 0.05, 0.95);
  const probeLocalMa = clamp(nozzle.sampleMachAt(probeNx), 0.15, 3.5);
  const state = computeConservativeState(1.225, probeLocalMa, 0.0, 288.15);
  return { probeNx, probeLocalMa, state };
}

/** Local Mach number at the acoustic emitter probe position via exact Area-Mach solver. */
function getProbeLocalMach(
  sim: MachYPlusSim,
  params: LabParams,
  probeNxOverride?: number
): number {
  const mach = clamp(Number(params.mach ?? 0.72), 0.3, 2.6);
  const camber = getEffectiveCamber(sim, params);
  const probeNx = clamp(probeNxOverride ?? sim.emitterNx, 0.05, 0.95);
  const nozzle = solveQuasi1DNozzle(mach, camber, 61);
  return clamp(nozzle.sampleMachAt(probeNx), 0.15, 3.5);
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

/**
 * Evaluates upper and lower VKI-LS59-inspired curved turbine blade passage walls
 * for normalized x in [0, 1].
 */
function passageWalls(
  nx: number,
  camber: number,
  inner: SafeRect
): { yTop: number; yBot: number; throatNx: number } {
  const throatNx = 0.52;
  // Curved turning turbine passage: converges toward throat, curves gently upward/downward
  const sCurve = 0.08 * inner.h * Math.sin(nx * Math.PI * 1.15 - 0.35);
  const pinch =
    camber * inner.h * 0.72 * Math.exp(-Math.pow((nx - throatNx) / 0.22, 2));
  const baseHalfGap = inner.h * 0.37;
  const halfGap = Math.max(inner.h * 0.11, baseHalfGap - pinch * 0.5);
  const midY = inner.cy + sCurve;
  return {
    yTop: midY - halfGap,
    yBot: midY + halfGap,
    throatNx
  };
}

function yPlusTone(yp: number): {
  color: string;
  label: string;
  tone: HudMetric["tone"];
} {
  if (yp <= 1.0) {
    return {
      color: PALETTE.green,
      label: "Wall-Resolved (y+ ≤ 1)",
      tone: "green"
    };
  }
  if (yp < 30.0) {
    return {
      color: PALETTE.blue,
      label: "Buffer Layer (1 < y+ < 30)",
      tone: "blue"
    };
  }
  if (yp <= 300.0) {
    return {
      color: PALETTE.amber,
      label: "Log-Law Layer",
      tone: "amber"
    };
  }
  return {
    color: PALETTE.red,
    label: "Uniform Grid Failure",
    tone: "red"
  };
}

function computeYPlusLayout(
  outer: SafeRect,
  showWake: boolean,
  showNutHist: boolean
): {
  gridBox: BoxRect;
  wakeBox: BoxRect | null;
  histBox: BoxRect | null;
} {
  if (!showWake && !showNutHist) {
    return {
      gridBox: { x: outer.x, y: outer.y, w: outer.w, h: outer.h },
      wakeBox: null,
      histBox: null
    };
  }

  const isNarrow = outer.w < 540;
  const gap = isNarrow ? 8 : 12;

  if (showWake && showNutHist) {
    const topFrac = isNarrow ? 0.34 : 0.48;
    const topH = Math.max(76, Math.floor((outer.h - gap) * topFrac));
    const botY = outer.y + topH + gap;
    const botH = Math.max(80, outer.h - topH - gap);
    const botSafe: SafeRect = {
      x: outer.x,
      y: botY,
      w: outer.w,
      h: botH,
      cx: outer.x + outer.w * 0.5,
      cy: botY + botH * 0.5,
      fullW: outer.fullW,
      fullH: outer.fullH
    };
    const botPanels = computeResponsiveTwoPanels(botSafe, true, true, {
      pad: 0,
      gap,
      leftFrac: 0.56,
      topFrac: 0.5,
      minSideBySideW: 540
    });
    return {
      gridBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
      wakeBox: botPanels.left,
      histBox: botPanels.right
    };
  }

  const topH = Math.max(80, Math.floor((outer.h - gap) * 0.48));
  const botBox: BoxRect = {
    x: outer.x,
    y: outer.y + topH + gap,
    w: outer.w,
    h: Math.max(72, outer.h - topH - gap)
  };
  return {
    gridBox: { x: outer.x, y: outer.y, w: outer.w, h: topH },
    wakeBox: showWake ? botBox : null,
    histBox: showNutHist ? botBox : null
  };
}

const Lab11Inspector: React.FC<LabInspectorProps<MachYPlusSim>> = ({
  sim,
  params
}) => {
  const mode = String(params.mode ?? "mach");
  const mach = clamp(Number(params.mach ?? 0.72), 0.3, 2.6);
  const camber = getEffectiveCamber(sim, params);
  const re = getReynolds(params);
  const yMicrons = getEffectiveYMicrons(sim, params);

  if (mode === "mach") {
    const nozzle = solveQuasi1DNozzle(mach, camber, 61);
    const evalMach = nozzle.hasShock ? nozzle.shockMach1 : nozzle.throatMach;
    const rh = computeRankineHugoniot(evalMach);
    const { state } = getProbeConservativeState(nozzle, sim.emitterNx);

    // SVG plot: Rankine-Hugoniot p2/p1 vs Ma1 in [0.4, 2.8]
    const W = 264;
    const H = 128;
    const padL = 32;
    const padR = 10;
    const padT = 12;
    const padB = 22;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const xOfM = (m: number) => padL + ((m - 0.4) / 2.4) * pw;
    const yOfP = (p: number) => padT + ph - (clamp(p, 1, 9.5) - 1) / 8.5 * ph;

    const pts: string[] = [];
    for (let i = 0; i <= 48; i++) {
      const m = 0.4 + (i / 48) * 2.4;
      const p = computeRankineHugoniot(m).pressureRatio;
      pts.push(`${xOfM(m).toFixed(1)},${yOfP(p).toFixed(1)}`);
    }
    const dotX = xOfM(clamp(evalMach, 0.4, 2.8));
    const dotY = yOfP(rh.pressureRatio);
    const sonicX = xOfM(1.0);

    return React.createElement(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: "8px" } },
      React.createElement(
        "div",
        { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
        "Rankine-Hugoniot Shock Jump p₂/p₁ vs Ma₁"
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
        // Sonic line Ma = 1
        React.createElement("line", {
          x1: sonicX,
          y1: padT,
          x2: sonicX,
          y2: padT + ph,
          stroke: PALETTE.mute,
          strokeDasharray: "3 3",
          strokeWidth: 1
        }),
        React.createElement(
          "text",
          {
            x: sonicX + 3,
            y: padT + 9,
            fontSize: "8.5",
            fill: PALETTE.mute,
            fontFamily: "ui-monospace, monospace"
          },
          "Ma=1"
        ),
        // Axes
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
        // Y ticks
        [1, 4.5, 9].map((val) =>
          React.createElement(
            "text",
            {
              key: val,
              x: padL - 4,
              y: yOfP(val) + 3,
              textAnchor: "end",
              fontSize: "8.5",
              fill: PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            val.toFixed(1)
          )
        ),
        // X ticks
        [0.5, 1.0, 2.0, 2.8].map((val) =>
          React.createElement(
            "text",
            {
              key: val,
              x: xOfM(val),
              y: H - 6,
              textAnchor: "middle",
              fontSize: "8.5",
              fill: PALETTE.sub,
              fontFamily: "ui-monospace, monospace"
            },
            val.toFixed(1)
          )
        ),
        // Curve
        React.createElement("polyline", {
          points: pts.join(" "),
          fill: "none",
          stroke: PALETTE.orange,
          strokeWidth: 2
        }),
        // Live dot
        React.createElement("circle", {
          cx: dotX,
          cy: dotY,
          r: 4.5,
          fill: rh.isSupersonic ? PALETTE.orange : PALETTE.blue,
          stroke: "#ffffff",
          strokeWidth: 1.5
        })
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
              border: `1px solid ${PALETTE.line}`
            }
          },
          `ρ=${state.rho.toFixed(2)}  ρu=${state.rou.toFixed(0)}`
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
          React.createElement("div", null, `ρE=${(state.roe / 1000).toFixed(1)}k`),
          React.createElement("div", null, `p₀₂/p₀₁=${rh.stagnationPressureRatio.toFixed(3)}`)
        )
      )
    );
  }

  // y+ mode inspector: Semilog u+ vs log10(y+) + mini nu_t vs rho*E distribution bars
  const uInf = mach * 340.3;
  const yp = computeYPlusMetrics({ yMicrons, reynolds: re, uInf });
  const tone = yPlusTone(yp.yPlus);
  const prof = computeNutVsRoeProfile(re);

  const W = 264;
  const H = 112;
  const padL = 28;
  const padR = 10;
  const padT = 10;
  const padB = 20;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const xOfLogY = (ly: number) => padL + (clamp(ly, -0.3, 3.6) + 0.3) / 3.9 * pw;
  const yOfU = (u: number) => padT + ph - (clamp(u, 0, 26) / 26) * ph;

  const curvePts: string[] = [];
  for (let i = 0; i <= 50; i++) {
    const ly = -0.3 + (i / 50) * 3.9;
    const uVal = lawOfTheWallUPlus(Math.pow(10, ly));
    curvePts.push(`${xOfLogY(ly).toFixed(1)},${yOfU(uVal).toFixed(1)}`);
  }
  const curLogY = Math.log10(Math.max(0.5, yp.yPlus));
  const dotX = xOfLogY(curLogY);
  const dotY = yOfU(yp.uPlus);

  return React.createElement(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: "8px" } },
    React.createElement(
      "div",
      { style: { fontSize: "11px", color: PALETTE.sub, fontWeight: 600 } },
      "Law of the Wall u⁺(log₁₀ y⁺)"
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
      // Shaded regions: viscous (<0.7), buffer (0.7..1.48), log (1.48..2.48), red (>2.48)
      React.createElement("rect", {
        x: padL,
        y: padT,
        width: xOfLogY(Math.log10(5)) - padL,
        height: ph,
        fill: "rgba(27, 175, 122, 0.08)"
      }),
      React.createElement("rect", {
        x: xOfLogY(Math.log10(30)),
        y: padT,
        width: xOfLogY(Math.log10(300)) - xOfLogY(Math.log10(30)),
        height: ph,
        fill: "rgba(237, 161, 0, 0.09)"
      }),
      React.createElement("rect", {
        x: xOfLogY(Math.log10(300)),
        y: padT,
        width: padL + pw - xOfLogY(Math.log10(300)),
        height: ph,
        fill: "rgba(227, 73, 72, 0.09)"
      }),
      React.createElement("polyline", {
        points: curvePts.join(" "),
        fill: "none",
        stroke: PALETTE.ink,
        strokeWidth: 2
      }),
      React.createElement("circle", {
        cx: dotX,
        cy: dotY,
        r: 4.5,
        fill: tone.color,
        stroke: "#ffffff",
        strokeWidth: 1.5
      }),
      [0, 1, 2, 3].map((ly) =>
        React.createElement(
          "text",
          {
            key: ly,
            x: xOfLogY(ly),
            y: H - 5,
            textAnchor: "middle",
            fontSize: "8.5",
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          `10^${ly}`
        )
      )
    ),
    React.createElement(
      "div",
      { style: { fontSize: "10.5px", color: PALETTE.sub, fontWeight: 600 } },
      `Log-Binned SA νₜ [10⁻⁶..10⁻² m²/s] (max ${prof.nutMaxRatio.toFixed(0)}ν)`
    ),
    React.createElement(
      "svg",
      {
        viewBox: `0 0 ${W} 80`,
        style: {
          width: "100%",
          height: "auto",
          background: "#f8fafc",
          borderRadius: "8px",
          border: `1px solid ${PALETTE.line}`
        }
      },
      React.createElement(
        "text",
        { x: 24, y: 11, textAnchor: "end", fontSize: "8", fill: PALETTE.sub, fontFamily: "ui-monospace, monospace" },
        "45%"
      ),
      React.createElement(
        "text",
        { x: 24, y: 52, textAnchor: "end", fontSize: "8", fill: PALETTE.sub, fontFamily: "ui-monospace, monospace" },
        "0%"
      ),
      React.createElement("line", {
        x1: 28,
        y1: 52,
        x2: W - 8,
        y2: 52,
        stroke: PALETTE.line,
        strokeWidth: 1
      }),
      prof.bins.map((_, i) => {
        const bw = (W - 36) / prof.bins.length;
        const x = 28 + i * bw;
        const maxShare = 0.45;
        const hRoe = clamp(prof.roeShare[i] / maxShare, 0, 1) * 44;
        const hNut = clamp(prof.nutShare[i] / maxShare, 0, 1) * 44;
        return React.createElement(
          "g",
          { key: i },
          React.createElement("rect", {
            x: x + 1,
            y: 52 - hRoe,
            width: bw * 0.42,
            height: hRoe,
            rx: 1.5,
            fill: PALETTE.blue,
            opacity: 0.8
          }),
          React.createElement("rect", {
            x: x + bw * 0.48,
            y: 52 - hNut,
            width: bw * 0.42,
            height: hNut,
            rx: 1.5,
            fill: PALETTE.orange,
            opacity: 0.85
          })
        );
      }),
      React.createElement(
        "text",
        { x: 28, y: 62, fontSize: "7.5", fill: PALETTE.mute, fontFamily: "ui-monospace, monospace" },
        "10⁻⁶"
      ),
      React.createElement(
        "text",
        { x: 28 + (W - 36) * 0.5, y: 62, textAnchor: "middle", fontSize: "7.5", fill: PALETTE.mute, fontFamily: "ui-monospace, monospace" },
        "10⁻⁴ m²/s"
      ),
      React.createElement(
        "text",
        { x: W - 8, y: 62, textAnchor: "end", fontSize: "7.5", fill: PALETTE.mute, fontFamily: "ui-monospace, monospace" },
        "10⁻²"
      ),
      React.createElement(
        "text",
        {
          x: 10,
          y: 75,
          fontSize: "8",
          fill: PALETTE.blue,
          fontFamily: "ui-monospace, monospace"
        },
        "■ ρE: norm [0..1]"
      ),
      React.createElement(
        "text",
        {
          x: 122,
          y: 75,
          fontSize: "8",
          fill: PALETTE.orange,
          fontFamily: "ui-monospace, monospace"
        },
        "■ νₜ: log₁₀ [10⁻⁶..10⁻²]"
      )
    )
  );
};

export const lab11MachYplus: LabDefinition<MachYPlusSim> = {
  slug: "compressible-mach-yplus",
  code: "1.1",
  pillarId: "pillar1",
  title: "Mach Shocks, Navier-Stokes & y+ Layers",
  shortTitle: "Mach & y+",
  subtitle:
    "Compressible conservation laws, Rankine-Hugoniot throat shocks, anisotropic y+ boundary layers, and Von Kármán wakes.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "stream",
  controlsSummary:
    "Switch between Mach Passage & y+ Boundary Layer modes; drag handles directly on the canvas.",
  landmarkPapers: ["anderson2010", "pope2000", "jia2026conformal"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-turbine-blade",
      kicker: "Turbine Aerodynamics",
      title: "Three Questions Every Turbine-Blade Engineer Must Answer",
      body: "Inside a jet engine, scorching gas squeezes through curved metal turbine passages at hundreds of meters per second. On screen is a cross-section of one blade passage with streamlines flowing left to right. Before designing a single blade, engineers must answer three physical puzzles: how fast pressure warnings travel, where abrupt shock fronts jump pressure, and how thin grid cells at the metal wall must be to measure friction drag.",
      callout: "Gas speeds up as the curved turbine blades pinch the middle passage into a narrow throat.",
      presetPatch: { mode: "mach", mach: 0.55, camber: 0.24, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["passage"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.54, ny: 0.50 }
    },
    {
      id: "intro-2-mach-sound",
      kicker: "Acoustic Reach",
      title: "How Sound Waves Warn Moving Air (Mach Number)",
      body: "A moving pressure disturbance emits circular sound ripples expanding at sound speed `a` (~340 m/s in sea-level air). **Mach number `Ma = U / a`** divides air speed `U` by `a`. Below Mach 1 (subsonic, **elliptic** two-way coupling), blue ripples outrun the flow and warn upstream fluid in all directions so approaching air adjusts smoothly ahead of the narrow throat.",
      callout: "Blue circles travel faster than the subsonic stream, carrying pressure warnings upstream.",
      presetPatch: { mode: "mach", mach: 0.55, camber: 0.18, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["passage", "acoustic"],
      focusHandles: [],
      hudIndices: [0, 2],
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.54, ny: 0.50 }
    },
    {
      id: "intro-3-mach-cone",
      kicker: "Supersonic Cones",
      title: "Past Mach 1: Trailing Cones and Conservative State U",
      body: "Push inflow past `Ma = 1` (supersonic, **hyperbolic** one-way propagation): sound ripples can no longer swim upstream and instead pile behind an orange trailing **Mach cone** (`sin μ = 1 / Ma`). Because shocks jump pressure abruptly, compressible solvers track the top-left conservative vector **`U = [ρ, ρu, ρv, ρE]`**, storing mass density `ρ`, horizontal and vertical momentum (`ρu`, `ρv`), and total energy per volume `ρE`.",
      callout: "Past Mach 1, upstream fluid gets zero warning until it crosses the orange trailing Mach cone.",
      presetPatch: { mode: "mach", mach: 1.80, camber: 0.18, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["passage", "acoustic", "state_vec"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.54, ny: 0.50 }
    },
    {
      id: "intro-4-throat-shock",
      kicker: "Choked Nozzles",
      title: "VKI-LS59 Throat Choking and Rankine-Hugoniot Shocks",
      body: "In this **VKI-LS59** turbine cascade (a classic von Karman Institute test geometry), pinching the passage speeds subsonic air until the narrowest **throat** hits `Ma = 1` (**choked** at peak mass flow). Supersonic exit air then snaps back to subsonic across a stationary orange **normal shock** obeying **Rankine-Hugoniot** mass, momentum, and energy conservation: static pressure spikes from upstream `1` to downstream `2` (`p₂/p₁ > 1`), while entropy rises and usable **stagnation pressure** drops (`p₀₂ < p₀₁`), unlike smooth reversible **isentropic** flow.",
      callout: "Orange normal shocks jump static pressure p₂/p₁ upward while irreversibly losing stagnation pressure p₀.",
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.32, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["passage", "acoustic", "shock", "state_vec"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.54, ny: 0.50 }
    },
    {
      id: "intro-5-yplus-wall",
      kicker: "Near-Wall Friction",
      title: "Reynolds Number, No-Slip Walls, and the u(y) Profile",
      body: "Now zoom onto the solid blade surface. **Reynolds number `Re = U L / ν`** compares fluid inertia to kinematic viscosity `ν`. Friction pins air right at the hatched wall to zero speed (**no-slip**, `u = 0`), bending the blue **`u(y)`** velocity arrows steeply inside a razor-thin boundary layer. Measuring wall distance in friction units `y⁺ = y u_τ / ν` (with friction velocity `u_τ = √(τ_w/ρ)` from wall shear stress `τ_w` and air density `ρ`) forces green cells at `y⁺ ≤ 1` to stretch `25×` to `800×`, whereas `1×` uniform cubes skip the layer completely.",
      callout: "Green stretched cells resolve the steep blue u(y) arrow profile at y⁺ ≤ 1; coarse uniform cells miss it.",
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["bl_grid"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.10, nx: 0.50, ny: 0.54 }
    },
    {
      id: "intro-6-wake-vortex",
      kicker: "Bluff-Body Wakes",
      title: "Von Kármán Vortex Shedding Behind an Obstacle",
      body: "Behind a blunt obstacle (such as a circular cylinder or thick blade trailing edge), near-wall boundary layers peel away from both sides and roll into alternating blue and orange swirling eddies called a **Von Kármán vortex street**. Those eddies shed at a remarkably steady dimensionless **Strouhal frequency** `St = f D / U_∞ ≈ 0.20`, turning smooth attached flow into an unsteady oscillating wake.",
      callout: "Alternating blue and orange vortices shed downstream behind the cylinder at Strouhal pitch St ≈ 0.20.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["bl_grid", "wake"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: true,
      camera: { scale: 1.04, nx: 0.50, ny: 0.50 }
    }
  ],
  defaultParams: {
    mode: "mach",
    mach: 0.72,
    camber: 0.32,
    yLog: 0.0,
    reynoldsExp: 6.3
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Inspection View",
      options: [
        { value: "mach", label: "Mach Passage" },
        { value: "yplus", label: "y+ & Wake" }
      ]
    },
    {
      kind: "slider",
      key: "mach",
      label: "Inflow Mach (Ma∞)",
      min: 0.3,
      max: 2.6,
      step: 0.05,
      format: (v) => v.toFixed(2),
      visibleWhen: (p) => String(p.mode ?? "mach") === "mach"
    },
    {
      kind: "slider",
      key: "camber",
      label: "Blade Throat Camber",
      min: 0.08,
      max: 0.38,
      step: 0.01,
      format: (v) => `${Math.round(v * 100)}%`,
      visibleWhen: (p) => String(p.mode ?? "mach") === "mach"
    },
    {
      kind: "slider",
      key: "yLog",
      label: "First Cell Height Δy₁",
      min: -0.3,
      max: 3.4,
      step: 0.05,
      format: (v) => {
        const um = Math.pow(10, v);
        return um < 10 ? `${um.toFixed(1)} µm` : `${Math.round(um)} µm`;
      },
      visibleWhen: (p) => String(p.mode ?? "mach") === "yplus"
    },
    {
      kind: "slider",
      key: "reynoldsExp",
      label: "Reynolds Number (Re)",
      min: 4.0,
      max: 7.0,
      step: 0.1,
      format: (v) => `10^${v.toFixed(1)}`,
      visibleWhen: (p) => String(p.mode ?? "mach") === "yplus"
    }
  ],
  presets: [
    {
      id: "subsonic-elliptic",
      label: "Subsonic Elliptic Warning",
      description: "Ma = 0.55: acoustic pressure waves outrun flow upstream.",
      params: { mode: "mach", mach: 0.55, camber: 0.18, yLog: 0.0, reynoldsExp: 6.0 }
    },
    {
      id: "transonic-vki",
      label: "VKI-LS59 Throat Shock",
      description: "Choked throat (Ma*=1) expands supersonically into a standing diverging-passage shock.",
      params: { mode: "mach", mach: 0.72, camber: 0.32, yLog: 0.0, reynoldsExp: 6.3 }
    },
    {
      id: "supersonic-cone",
      label: "Supersonic Mach Cone (Ma=2.0)",
      description: "Sharp 30° Mach cone & 4.5× Rankine-Hugoniot pressure jump.",
      params: { mode: "mach", mach: 2.0, camber: 0.2, yLog: 0.0, reynoldsExp: 6.5 }
    },
    {
      id: "yplus-resolved",
      label: "Wall-Resolved Mesh (y+ ≤ 1)",
      description: "Δy₁ = 1 µm anisotropic cells capture viscous sublayer.",
      params: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 }
    },
    {
      id: "uniform-grid-fail",
      label: "Blind Uniform Grid (y+ > 300)",
      description: "Δy₁ = 2000 µm skips the boundary layer, showing why uniform voxels fail.",
      params: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 3.3, reynoldsExp: 6.6 }
    }
  ],
  steps: [
    {
      id: "conservative-state",
      title: "Can Sound Escape Upstream?",
      body:
        "In Slides 2 and 3, we saw sound speed `a` (~340 m/s) set whether pressure warnings outrun moving air (`Ma = U / a < 1`, two-way reach) or fold behind a trailing orange Mach cone (`Ma > 1`, one-way reach). Drag the **Mach Probe** horizontally through the narrowing passage to see local `Probe Ma` and the top-left conservative vector `U = [ρ, ρu, ρv, ρE]` shift, then raise **Inflow Mach** to `1.35` or higher.",
      tryPrompt:
        "Push **Inflow Mach** to `1.35` or higher and drag **Mach Probe** to watch blue upstream rings fold into an orange **Mach cone**.",
      presetPatch: { mode: "mach", mach: 0.55, camber: 0.18, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["mach"],
      visibleLayers: ["passage", "acoustic", "state_vec"],
      focusHandles: ["emitter"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.56, ny: 0.50 },
      goal: {
        prompt: "Push `Inflow Mach (Ma∞)` to `≥ 1.35` so upstream acoustic waves vanish into a Mach cone.",
        check: (_sim, params) => Number(params.mach ?? 0.55) >= 1.35,
        progressText: (sim, params) => {
          const ma = Number(params.mach ?? 0.55);
          const localMa = getProbeLocalMach(sim as MachYPlusSim, params);
          return `Ma∞ = ${ma.toFixed(2)} (target ≥ 1.35) · Probe Ma = ${localMa.toFixed(2)}`;
        }
      },
      whyExplanation:
        "Below Mach 1, sound ripples travel faster than moving air and warn upstream fluid ahead of time (two-way elliptic reach). Once flow crosses Mach 1, every acoustic ripple gets swept downstream inside the orange Mach cone (strictly one-way hyperbolic propagation), so downstream shocks never leak unphysical pressure waves upstream.",
      takeaway:
        "Crossing Ma = 1 flips pressure communication from all-around two-way reach (elliptic) to strictly downstream inside a Mach cone (hyperbolic).",
      formalization: {
        label: "Mach Cone & Conservative State Vector",
        formula:
          "\\sin\\mu = \\frac{a}{U} = \\frac{1}{\\mathrm{Ma}}, \\quad U = [\\rho,\\;\\rho u,\\;\\rho v,\\;\\rho E]^\\top",
        note:
          "Compressible Navier-Stokes evolves conservative mass, momentum, and total energy $U$, closed by ideal-gas pressure $p = (\\gamma - 1)(\\rho E - \\frac{1}{2}\\rho|\\mathbf{u}|^2)$ and sound speed $a = \\sqrt{\\gamma R T}$ [@anderson2010].",
        citations: ["anderson2010"]
      }
    },
    {
      id: "mach-shocks",
      title: "When Squeezing Slows Flow Down",
      body:
        "Step 1 revealed how crossing `Ma = 1` locks sound waves downstream. Remarkably, the Area-Mach law `(Ma² − 1) dA / A` reverses sign at `Ma = 1` (where `dA` is the change in passage area `A`): squeezing a passage speeds subsonic air up yet slows supersonic air down. Drag **Throat Camber** down to pinch the VKI-LS59 throat to `Ma = 1`, creating an orange standing normal shock with `p₂/p₁ ≥ 2.00×`; afterward try raising `Ma∞` near `2.0` to observe supersonic deceleration directly.",
      tryPrompt:
        "Drag **Throat Camber** down (or slider up) until shock `p₂/p₁ ≥ 2.00×`; optionally test `Ma∞ = 2.0` afterward to watch supersonic deceleration.",
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.24, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["mach", "camber"],
      visibleLayers: ["passage", "acoustic", "shock", "state_vec"],
      focusHandles: ["camber", "emitter"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.55, ny: 0.50 },
      goal: {
        prompt: "Pinch `Blade Throat Camber` until the choked normal shock jump reaches `p₂/p₁ ≥ 2.00×`.",
        check: (sim, params) => {
          const mach = clamp(Number(params.mach ?? 0.72), 0.3, 2.6);
          const camber = getEffectiveCamber(sim as MachYPlusSim, params);
          const nozzle = solveQuasi1DNozzle(mach, camber, 61);
          return nozzle.hasShock && nozzle.shockPressureJump >= 2.0;
        },
        progressText: (sim, params) => {
          const mach = clamp(Number(params.mach ?? 0.72), 0.3, 2.6);
          const camber = getEffectiveCamber(sim as MachYPlusSim, params);
          const nozzle = solveQuasi1DNozzle(mach, camber, 61);
          return nozzle.hasShock
            ? `Shock p₂/p₁ = ${nozzle.shockPressureJump.toFixed(2)}× (target ≥ 2.00×)`
            : `No shock yet (Throat Ma = ${nozzle.throatMach.toFixed(2)})`;
        }
      },
      whyExplanation:
        "Squeezing the curved passage accelerates subsonic air until the narrowest throat chokes at Mach 1, after which supersonic expansion in the diverging exit snaps back to subsonic through a sharp normal shock. Across that Rankine-Hugoniot jump, static pressure spikes irreversibly while stagnation pressure drops. Because normal shocks are true discontinuities, compressible CFD solvers conserve mass, momentum, and energy fluxes rather than naive pointwise derivatives.",
      microCheck: {
        question:
          "Supersonic air ($\\mathrm{Ma} = 2.0$) enters a converging nozzle throat. What happens to its speed before reaching the minimum area?",
        options: [
          "It decelerates toward $\\mathrm{Ma} = 1$ as the passage narrows",
          "It accelerates even faster, just like subsonic flow",
          "It remains strictly constant regardless of area",
          "It instantly stops at zero velocity at the inlet lip"
        ],
        correctIndex: 0,
        hint: "In quasi-1D Area-Mach conservation, $(\\mathrm{Ma}^2 - 1)\\,dA/A$ reverses sign across $\\mathrm{Ma}=1$: subsonic flow speeds up when squeezed, supersonic flow slows down.",
        explanation:
          "Area-Mach conservation gives $\\frac{dU}{U} = \\frac{1}{\\mathrm{Ma}^2 - 1}\\frac{dA}{A}$: for $\\mathrm{Ma} > 1$ and $dA < 0$, $dU < 0$ so supersonic flow decelerates in a converging throat."
      },
      takeaway:
        "Area-Mach conservation reverses sign at Ma = 1: converging throats accelerate subsonic air into choked shocks, while decelerating supersonic air.",
      formalization: {
        label: "Rankine-Hugoniot Normal Shock Jumps",
        formula:
          "\\frac{p_2}{p_1} = 1 + \\frac{2\\gamma}{\\gamma+1}(\\mathrm{Ma}_1^2 - 1), \\qquad \\mathrm{Ma}_2^2 = \\frac{1 + \\frac{\\gamma-1}{2}\\mathrm{Ma}_1^2}{\\gamma \\mathrm{Ma}_1^2 - \\frac{\\gamma-1}{2}}",
        note:
          "Across a standing normal shock ($\\mathrm{Ma}_1 > 1$), mass, momentum, and total enthalpy are conserved while static pressure jumps and stagnation pressure $p_{02} < p_{01}$ drops irreversibly [@anderson2010].",
        citations: ["anderson2010"]
      }
    },
    {
      id: "yplus-boundary",
      title: "Zoom Into the Wall: The 800× Grid Tax",
      bridgePages: [
        {
          id: "bridge-3a-wall-units",
          kicker: "Concept Bridge",
          title: "From Mid-Passage Shocks to Wall Friction Units (y⁺ and u⁺)",
          body: "Steps 1 and 2 tracked fast compressible air in the open passage where friction barely acts. Zooming onto the solid blade surface, air sticks at zero speed (`u = 0`) and climbs across a micron-thin layer. Scaling distance by wall shear stress `τ_w` and air density `ρ` gives friction velocity `u_τ = √(τ_w / ρ)` and wall distance `y⁺ = y u_τ / ν`, while scaled speed is `u⁺ = u / u_τ`. Inside the viscous sublayer (`y⁺ ≤ 5`), `u⁺ = y⁺` linearly; across the buffer (`5 < y⁺ < 30`) into the log-law (`y⁺ ≥ 30`), `u⁺ = (1/κ) ln y⁺ + B` with `κ = 0.41` and `B = 5.2`.",
          callout: "Capturing true wall drag directly requires placing the first grid cell inside y⁺ ≤ 1 (microns thin!).",
          presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.54 }
        },
        {
          id: "bridge-3b-canvas-vs-inspector",
          kicker: "Concept Bridge",
          title: "Reading the Canvas Grid and u(y) Arrows vs. the u⁺ Inspector",
          body: "On the main canvas right now, stacked cell layers rise above the hatched solid wall while blue arrows on the right half draw the physical velocity profile `u(y)` climbing smoothly from `u = 0`. Green stretched layers (`25×` to `800×` wider than tall) pack inside `y⁺ ≤ 1`, whereas coarse `1×` uniform cells jump straight into the outer stream. If you open Sandbox mode's Inspector tab, a dedicated semilog chart also plots dimensionless `u⁺` against `log₁₀(y⁺)` across the viscous, buffer, and log-law zones.",
          callout: "Use the main canvas to inspect cell stretching against u(y) arrows, and the Sandbox Inspector for u⁺(log₁₀ y⁺).",
          presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.54 }
        }
      ],
      body:
        "On screen, near-wall grid cells rise above the hatched solid blade wall while blue arrows on the right half show the physical velocity profile `u(y)` climbing from zero (the Sandbox Inspector plots `u⁺` vs `log₁₀ y⁺`). Start at `Δy₁ = 1 µm` where green stretched cells resolve `y⁺ ≤ 1`. Now drag the **Δy₁ Height** handle upward past `1,000 µm` (or raise `Re` to thin the layer) until `y⁺ > 300` triggers the red `Uniform Grid Failure` badge (`1× uniform (skips BL!)`).",
      tryPrompt:
        "Drag the **Δy₁ Height** handle upward past `1000 µm` until the red `Uniform Grid Failure` warning triggers.",
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["yLog", "reynoldsExp"],
      visibleLayers: ["bl_grid"],
      focusHandles: ["dy1"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.55 },
      goal: {
        prompt: "Raise `First Cell Height Δy₁` above `1000 µm` (`y+ > 300`) to expose uniform-grid failure.",
        check: (sim, params) => {
          const mach = clamp(Number(params.mach ?? 0.45), 0.3, 2.6);
          const re = getReynolds(params);
          const yMicrons = getEffectiveYMicrons(sim as MachYPlusSim, params);
          const yp = computeYPlusMetrics({ yMicrons, reynolds: re, uInf: mach * 340.3 });
          return yp.yPlus > 300;
        },
        progressText: (sim, params) => {
          const mach = clamp(Number(params.mach ?? 0.45), 0.3, 2.6);
          const re = getReynolds(params);
          const yMicrons = getEffectiveYMicrons(sim as MachYPlusSim, params);
          const yp = computeYPlusMetrics({ yMicrons, reynolds: re, uInf: mach * 340.3 });
          const dyLabel = yMicrons < 10 ? `${yMicrons.toFixed(1)} µm` : `${Math.round(yMicrons)} µm`;
          return `Δy₁ = ${dyLabel} · y⁺ = ${yp.yPlus < 10 ? yp.yPlus.toFixed(2) : Math.round(yp.yPlus)} (target > 300)`;
        }
      },
      whyExplanation:
        "Friction pins air to zero speed right at the solid wall, forcing speed to climb steeply across a paper-thin sublayer measured in wall units y+. When the first cell grows too tall (y+ > 300), it skips both the linear sublayer and the log-law profile completely, mispredicting skin-friction drag and stall. This 25× to 800× near-wall stretching tax is why uniform voxel grids fail on high-Re wings unless paired with stretched meshes or log-law wall models.",
      takeaway:
        "Resolving y+ ≤ 1 at flight Reynolds numbers demands 25× to 800× stretched wall cells that isotropic Cartesian voxels skip completely.",
      formalization: {
        label: "Wall Units y+ & Law of the Wall",
        formula:
          "y^+ = \\frac{y\\,u_\\tau}{\\nu}, \\qquad u^+(y^+) \\approx \\begin{cases} y^+ & y^+ \\le 5 \\\\ \\frac{1}{0.41}\\ln y^+ + 5.2 & y^+ \\ge 30 \\end{cases}",
        note:
          "Inside the viscous sublayer ($y^+ \\le 5$), molecular shear dominates; resolving $y^+ \\le 1$ requires micron-thin first cells at $Re > 10^6$ [@pope2000].",
        citations: ["pope2000"]
      }
    },
    {
      id: "karman-nut",
      title: "Wake & Heavy-Tailed νₜ",
      bridgePages: [
        {
          id: "bridge-4a-rans-nut",
          kicker: "Concept Bridge",
          title: "Summarizing Turbulent Mixing With Eddy Viscosity νₜ and Log Bins",
          body: "Step 3 examined smooth attached friction on a wall. Behind a blunt cylinder, detached boundary layers shed unsteady turbulent eddies. Practical **RANS** (Reynolds-Averaged Navier-Stokes) solvers such as **Spalart-Allmaras (SA)** replace all those swirling fluctuations with an effective **eddy viscosity `νₜ`** (shown dimensionless as `νₜ/ν` or in `m²/s`). On the bottom-right log-binned histogram (equal factor-of-10 buckets from `10⁻⁶` to `10⁻² m²/s`), smooth bounded total energy `ρE` (blue) clusters tightly, whereas `νₜ` (orange) spans four orders of magnitude between quiet air and the wake.",
          callout: "Log-binned buckets expose multi-decade tails where linear histograms would crush 99% of cells into one bar.",
          presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid", "wake", "nut_hist"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body:
        "Step 3 zoomed into attached wall friction; now step behind a blunt cylinder where boundary layers peel off and roll into alternating blue and orange eddies (a **Von Kármán vortex street**) at Strouhal pitch `St = f D / U_∞ ≈ 0.20`. Beside the wake, compare bounded total energy `ρE` (blue) against Spalart-Allmaras eddy viscosity `νₜ` (orange) across log bins from `10⁻⁶` to `10⁻² m²/s`. Sweep **Wake Probe** through the shedding cores and shift `Re`.",
      tryPrompt:
        "Drag the **Wake Probe** through the shedding vortices and compare the orange `νₜ` and blue `ρE` histograms beside the wake.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["reynoldsExp", "yLog"],
      visibleLayers: ["bl_grid", "wake", "nut_hist"],
      focusHandles: ["wake"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Sweep the **Wake Probe** (or shift `Re` by `≥ 0.2` decades) to sample wake vorticity and heavy-tailed `νₜ`.",
        check: (sim, params) => {
          const s = sim as MachYPlusSim;
          const movedProbe = Math.hypot(s.wakeMarkerNx - 0.62, s.wakeMarkerNy - 0.5) > 0.08;
          const movedRe = Math.abs(Number(params.reynoldsExp ?? 6.3) - 6.3) >= 0.2;
          return movedProbe || movedRe;
        },
        progressText: (sim, params) => {
          const re = getReynolds(params);
          const prof = computeNutVsRoeProfile(re);
          const s = sim as MachYPlusSim;
          return `Wake x/L = ${s.wakeMarkerNx.toFixed(2)} · Peak νₜ/ν = ${prof.nutMaxRatio.toFixed(0)}×`;
        }
      },
      whyExplanation:
        "Blunt obstacles shed alternating blue and orange vortices in a periodic Von Karman street, where turbulent eddy viscosity jumps from near molecular viscosity in quiet freestream air to hundreds or thousands of times viscosity inside wake cores. Total energy ρE stays smooth and bounded everywhere. That multi-decade heavy-tailed skew is why CFD engineers inspect νₜ across logarithmic decades rather than on a linear scale.",
      microCheck: {
        question:
          "Why must a CFD engineer inspect Spalart-Allmaras eddy viscosity $\\nu_t/\\nu$ on a logarithmic scale rather than a linear scale like total energy $\\rho E$?",
        options: [
          "$\\nu_t/\\nu$ stays near zero in quiet freestream air yet spikes $10^2\\text{–}10^3\\times$ inside thin wakes (multi-decade skew)",
          "$\\nu_t/\\nu$ is strictly constant everywhere across laminar and turbulent regions",
          "$\\rho E$ becomes discontinuous at $y^+ = 1$ while $\\nu_t$ vanishes inside the wake",
          "$\\nu_t$ only takes negative integer values along solid no-slip walls"
        ],
        correctIndex: 0,
        hint: "Look at the orange log-binned histogram beside the wake: quiet cells sit near $10^{-6}$, while wake cores stretch up to $10^{-2}\\text{ m}^2/\\text{s}$.",
        explanation:
          "Because $\\nu_t$ spans several orders of magnitude between quiet outer air and turbulent shear wakes, linear scales squash most cells against zero while log decades reveal both regimes clearly [@pope2000]."
      },
      takeaway:
        "Turbulent eddy viscosity νₜ spans several orders of magnitude between quiet outer air and wake cores, requiring logarithmic scaling to resolve its heavy tail.",
      formalization: {
        label: "Strouhal Shedding & Heavy-Tailed SA νₜ",
        formula:
          "St = \\frac{f D}{U_\\infty} \\approx 0.198\\left(1 - \\frac{19.7}{Re}\\right), \\qquad \\nu_t/\\nu \\in [10^{-6},\\, 10^3]",
        note:
          "Cylinder wakes lock onto $St \\approx 0.20$ at high $Re$ [@pope2000], while heavy-tailed Spalart-Allmaras $\\nu_t$ skew motivates conformal prediction intervals [@jia2026conformal].",
        citations: ["pope2000", "jia2026conformal"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab11-q1-mach-cone-angle",
      title: "Computing Supersonic Mach Cone Angle",
      question:
        "Air flows past a probe at Mach 2.0. Using sin μ = 1 / Ma, what is the half-angle μ of the trailing Mach cone?",
      options: [
        "μ = 60° because cos μ = 1/2",
        "μ = 30° because sin 30° = 1/2",
        "μ = 90° because sound waves travel straight sideways",
        "μ = 15° because the angle divides by Ma squared"
      ],
      correctIndex: 1,
      hint: "Solve sin μ = 1 / 2.0 for the acute angle μ in degrees.",
      explanation:
        "In one unit of time, a sound wave spreads radius a while the moving flow sweeps it downstream distance U. The tangent triangle gives sin μ = a / U = 1 / Ma. At Ma = 2.0, sin μ = 0.5 gives μ = 30°; faster Mach numbers fold the cone sharper.",
      presetPatch: { mode: "mach", mach: 2.0, camber: 0.2, yLog: 0.0, reynoldsExp: 6.5 },
      visibleLayers: ["acoustic"],
      hudIndices: [0, 2]
    },
    {
      id: "lab11-q2-normal-shock-jump",
      title: "Physical Jumps Across a Standing Normal Shock",
      question:
        "When supersonic flow passes through a stationary normal shock inside a turbine exit, what happens to static pressure p, Mach number Ma, and stagnation pressure p₀?",
      options: [
        "Static pressure drops, Mach speeds up, and stagnation pressure rises",
        "All three remain completely unchanged because energy is conserved",
        "Static pressure jumps up abruptly, Mach drops subsonic (Ma₂ < 1), and stagnation pressure p₀ drops irreversibly",
        "Static pressure jumps up while flow stays supersonic (Ma₂ > Ma₁)"
      ],
      correctIndex: 2,
      hint: "Remember Rankine-Hugoniot normal shocks compress air abruptly and pay a second-law entropy loss.",
      explanation:
        "A normal shock decelerates supersonic air suddenly to subsonic speed (Ma₂ < 1), converting kinetic energy into higher static pressure (p₂ > p₁) and temperature. Because compression across a shock is irreversible, entropy increases and usable stagnation pressure drops (p₀₂ < p₀₁).",
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.32, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["acoustic", "shock"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab11-q3-yplus-formula",
      title: "Meaning of Dimensionless Wall Unit y+",
      question:
        "If Reynolds number Re increases sharply on an aircraft wing (faster air, thinner boundary layer), how must first cell height Δy₁ change to keep y⁺ = 1?",
      options: [
        "Δy₁ can stay fixed at 2,000 µm on a uniform cubic voxel grid",
        "Δy₁ must grow thicker proportionally to air speed U",
        "Δy₁ only affects cells far outside the wake core",
        "Δy₁ must shrink much thinner because higher wall shear raises friction velocity u_τ"
      ],
      correctIndex: 3,
      hint: "Look at y⁺ = y u_τ / ν: if u_τ grows while y⁺ stays fixed at 1, what must happen to physical height y?",
      explanation:
        "Faster flow increases wall shear stress τ_w and friction velocity u_τ = √(τ_w/ρ). Holding y⁺ = y u_τ / ν ≤ 1 therefore demands shrinking physical height y = Δy₁ down to single microns, driving extreme anisotropic cell stretching near high-Re wings.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.8 },
      visibleLayers: ["bl_grid"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab11-q4-wall-law",
      title: "Sublayer vs Log-Law Regions",
      question:
        "Which velocity law applies right next to the no-slip solid wall inside the viscous sublayer (y⁺ ≤ 5)?",
      options: [
        "Linear molecular-shear profile: u⁺ ≈ y⁺",
        "Logarithmic turbulent profile: u⁺ ≈ (1/0.41) ln y⁺ + 5.2",
        "Constant freestream velocity: u = U_∞ all the way to y = 0",
        "Reversed negative velocity u⁺ < 0 everywhere on a flat plate"
      ],
      correctIndex: 0,
      hint: "Right at the wall (y = 0), turbulent eddies are damped out so molecular viscosity creates a straight linear slope.",
      explanation:
        "Within y⁺ ≤ 5, velocity fluctuations vanish at the solid boundary, so molecular viscosity dominates and velocity climbs linearly with wall distance (u⁺ = y⁺). Beyond y⁺ ≥ 30, turbulent eddies dominate and yield the logarithmic law of the wall.",
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["bl_grid"],
      hudIndices: [0, 1]
    },
    {
      id: "lab11-q5-strouhal-wake",
      title: "Strouhal Frequency in Bluff-Body Wakes",
      question:
        "Behind a cylinder of diameter D = 0.1 m in air moving at U_∞ = 20 m/s, Von Kármán vortices lock near St ≈ 0.20. Roughly what shedding frequency f = St · U_∞ / D results?",
      options: [
        "f ≈ 4 Hz",
        "f ≈ 200 Hz",
        "f ≈ 40 Hz",
        "f ≈ 0.001 Hz"
      ],
      correctIndex: 2,
      hint: "Multiply 0.20 × 20 first, then divide by diameter 0.1 m.",
      explanation:
        "From St = f D / U_∞, solving for shedding frequency gives f = (0.20 × 20) / 0.1 = 4 / 0.1 = 40 Hz. Doubling flow speed or halving obstacle diameter doubles the vortex shedding pitch (the same physics behind humming power lines in wind).",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["wake", "nut_hist"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "ns-conservative",
      title: "Compressible Navier-Stokes in Conservative Form",
      category: "theory",
      formula:
        "\\frac{\\partial}{\\partial t}\\begin{bmatrix}\\rho\\\\\\rho\\mathbf{u}\\\\\\rho E\\end{bmatrix} + \\nabla\\cdot\\begin{bmatrix}\\rho\\mathbf{u}\\\\\\rho\\mathbf{u}\\otimes\\mathbf{u}+p\\mathbf{I}-\\boldsymbol{\\tau}\\\\(\\rho E+p)\\mathbf{u}-\\boldsymbol{\\tau}\\cdot\\mathbf{u}+\\mathbf{q}\\end{bmatrix} = 0",
      markdown:
        "Solving in **conservative variables** $(\\rho, \\rho\\mathbf{u}, \\rho E)$ ensures discrete mass, momentum, and total energy fluxes telescope cleanly across finite-volume faces, which is essential for capturing sharp shock speeds without unphysical entropy generation [@anderson2010].",
      citations: ["anderson2010"]
    },
    {
      id: "rh-cones",
      title: "Rankine-Hugoniot Jumps & Acoustic Mach Cones",
      category: "theory",
      formula:
        "\\frac{p_2}{p_1} = 1 + \\frac{2\\gamma}{\\gamma+1}(M_1^2 - 1), \\qquad \\sin\\mu = \\frac{a}{U} = \\frac{1}{Ma}",
      markdown:
        "Across a steady normal shock of infinitesimal thickness, mass, momentum, and stagnation enthalpy are conserved while entropy rises strictly for $M_1 > 1$. Upstream disturbances cannot cross the Mach cone half-angle $\\mu$, converting the PDE character from elliptic to hyperbolic [@anderson2010].",
      citations: ["anderson2010"]
    },
    {
      id: "rans-sa-nut",
      title: "Turbulence RANS Closure & Heavy-Tailed SA νₜ",
      category: "systems",
      formula:
        "y^+ = \\frac{y\\,u_\\tau}{\\nu}, \\qquad u^+(y^+) \\approx \\begin{cases} y^+ & y^+ \\le 5 \\\\ \\frac{1}{0.41}\\ln y^+ + 5.2 & y^+ \\ge 30 \\end{cases}",
      markdown:
        "Industrial CFD replaces DNS with Reynolds-Averaged Navier-Stokes (RANS) closures such as Spalart-Allmaras, introducing turbulent eddy viscosity $\\nu_t$ [@pope2000]. Because $\\nu_t$ grows as $(y^+)^3$ in the viscous sublayer and peaks by $10^2\\text{–}10^3\\times$ in the outer wake, ML surrogates suffer severe skew unless calibrated with heteroscedastic / conformal bounds [@jia2026conformal].",
      citations: ["pope2000", "jia2026conformal"]
    }
  ],
  initSim: (params) => ({
    emitterNx: 0.57,
    emitterNy: 0.5,
    wakeMarkerNx: 0.62,
    wakeMarkerNy: 0.5,
    yLogOverride: null,
    camberOverride: null,
    lastParamYLog: Number(params.yLog ?? 0.0),
    lastParamCamber: Number(params.camber ?? 0.32),
    pulsePhase: 0
  }),
  stepSim: (sim, dt) => {
    sim.pulsePhase = (sim.pulsePhase + dt * 1.15) % 1000;
  },
  resetSim: (sim, params) => {
    sim.emitterNx = 0.57;
    sim.emitterNy = 0.5;
    sim.wakeMarkerNx = 0.62;
    sim.wakeMarkerNy = 0.5;
    sim.yLogOverride = null;
    sim.camberOverride = null;
    sim.lastParamYLog = Number(params.yLog ?? 0.0);
    sim.lastParamCamber = Number(params.camber ?? 0.32);
    sim.pulsePhase = 0;
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "mach");
    const mach = clamp(Number(params.mach ?? 0.72), 0.3, 2.6);
    const camber = getEffectiveCamber(sim, params);
    const re = getReynolds(params);

    if (mode === "mach") {
      const nozzle = solveQuasi1DNozzle(mach, camber, 61);
      const evalMach = nozzle.hasShock ? nozzle.shockMach1 : nozzle.throatMach;
      const rh = computeRankineHugoniot(evalMach);
      const probeLocalMa = nozzle.sampleMachAt(sim.emitterNx);
      const probeRh = computeRankineHugoniot(probeLocalMa);
      return [
        {
          label: "Throat Ma",
          value: nozzle.throatMach.toFixed(2),
          tone: nozzle.throatMach >= 1 ? "orange" : "blue"
        },
        {
          label: "Shock p₂/p₁",
          value: nozzle.hasShock ? rh.pressureRatio.toFixed(2) + "×" : "None (1.00×)",
          tone: nozzle.hasShock ? "orange" : "green"
        },
        {
          label: "Mach Cone μ",
          value: probeRh.isSupersonic ? `${probeRh.machConeAngleDeg.toFixed(1)}°` : "Elliptic",
          tone: probeRh.isSupersonic ? "purple" : "blue"
        },
        {
          label: nozzle.hasShock ? "Post-Shock Ma₂" : "Probe Ma",
          value: nozzle.hasShock ? rh.mach2.toFixed(2) : probeLocalMa.toFixed(2),
          tone: "ink"
        }
      ];
    }

    const yMicrons = getEffectiveYMicrons(sim, params);
    const uInf = mach * 340.3;
    const yp = computeYPlusMetrics({ yMicrons, reynolds: re, uInf });
    const tone = yPlusTone(yp.yPlus);
    return [
      {
        label: "First Cell y⁺",
        value: yp.yPlus < 10 ? yp.yPlus.toFixed(2) : Math.round(yp.yPlus).toString(),
        tone: tone.tone
      },
      {
        label: "Wall Law u⁺",
        value: yp.uPlus.toFixed(1),
        tone: "ink"
      },
      {
        label: "Strouhal St",
        value: yp.strouhal.toFixed(3),
        tone: "purple"
      },
      {
        label: "Regime",
        value:
          yp.yPlus <= 1
            ? "Resolved"
            : yp.yPlus < 30
            ? "Buffer"
            : yp.yPlus <= 300
            ? "Log-Law"
            : "Grid Fail",
        tone: tone.tone
      }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "mach");
    const outer = insetSafe(safe, 16);

    if (mode === "mach") {
      // Match panel inner rect from drawPanelFrame
      const headerH = outer.w < 460 ? 30 : 34;
      const pad = outer.w < 460 ? 10 : 12;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(40, outer.w - pad * 2);
      const innerH = Math.max(40, outer.h - headerH - pad);
      const inner: SafeRect = {
        x: innerX,
        y: innerY,
        w: innerW,
        h: innerH,
        cx: innerX + innerW * 0.5,
        cy: innerY + innerH * 0.5,
        fullW: outer.fullW,
        fullH: outer.fullH
      };
      const camber = getEffectiveCamber(state.sim, state.params);
      const walls = passageWalls(0.52, camber, inner);
      const ex = inner.x + state.sim.emitterNx * inner.w;
      const ey = inner.y + state.sim.emitterNy * inner.h;
      const allHandles: DragHandle[] = [
        {
          id: "emitter",
          x: ex,
          y: clamp(ey, walls.yTop + 14, walls.yBot - 14),
          radius: 9,
          label: "Mach Probe"
        },
        {
          id: "camber",
          x: inner.x + walls.throatNx * inner.w,
          y: walls.yTop,
          radius: 8,
          label: "Throat Camber"
        }
      ];
      return state.mode === "guided"
        ? allHandles.filter((h) => isHandleFocused(state, h.id))
        : allHandles;
    }

    const showWake = hasLayer(state, "wake");
    const showNutHist = hasLayer(state, "nut_hist");
    const { gridBox, wakeBox } = computeYPlusLayout(outer, showWake, showNutHist);

    state.sim._yplusGridBox = gridBox;
    state.sim._yplusWakeBox = wakeBox;

    const gridHeaderH = gridBox.h < 148 ? 22 : gridBox.w < 460 ? 30 : 34;
    const gridPad = gridBox.h < 148 ? 8 : gridBox.w < 460 ? 10 : 12;
    const topInnerY = gridBox.y + gridHeaderH;
    const topInnerH = Math.max(36, gridBox.h - gridHeaderH - gridPad);
    const wallY = topInnerY + topInnerH - 20;
    const yLog = Math.log10(getEffectiveYMicrons(state.sim, state.params));
    const t = (yLog + 0.3) / 3.7;
    const cellPx = lerp(12, Math.max(24, topInnerH - 34), t);

    const handles: DragHandle[] = [
      {
        id: "dy1",
        x: gridBox.x + gridBox.w * 0.32,
        y: wallY - cellPx,
        radius: 8,
        label: "Δy₁ Height"
      }
    ];
    if (wakeBox) {
      const wakeHeaderH = wakeBox.h < 148 ? 22 : wakeBox.w < 460 ? 30 : 34;
      const wakePad = wakeBox.h < 148 ? 8 : wakeBox.w < 460 ? 10 : 12;
      const botInnerX = wakeBox.x + wakePad;
      const botInnerY = wakeBox.y + wakeHeaderH;
      const botInnerW = Math.max(40, wakeBox.w - wakePad * 2);
      const botInnerH = Math.max(36, wakeBox.h - wakeHeaderH - wakePad);
      handles.push({
        id: "wake",
        x: botInnerX + state.sim.wakeMarkerNx * botInnerW,
        y: botInnerY + state.sim.wakeMarkerNy * botInnerH,
        radius: 8,
        label: "Wake Probe"
      });
    }
    return state.mode === "guided"
      ? handles.filter((h) => isHandleFocused(state, h.id))
      : handles;
  },
  onDrag: (handleId, ctx, sim) => {
    const outer = insetSafe(ctx.safe, 16);
    if (handleId === "emitter") {
      const headerH = outer.w < 460 ? 30 : 34;
      const pad = outer.w < 460 ? 10 : 12;
      const innerX = outer.x + pad;
      const innerY = outer.y + headerH;
      const innerW = Math.max(40, outer.w - pad * 2);
      const innerH = Math.max(40, outer.h - headerH - pad);
      sim.emitterNx = clamp((ctx.x - innerX) / innerW, 0.14, 0.86);
      sim.emitterNy = clamp((ctx.y - innerY) / innerH, 0.24, 0.76);
      return;
    }
    if (handleId === "camber") {
      const headerH = outer.w < 460 ? 30 : 34;
      const pad = outer.w < 460 ? 10 : 12;
      const innerY = outer.y + headerH;
      const innerH = Math.max(40, outer.h - headerH - pad);
      // Higher y (pushed downward toward center) = higher camber pinch
      const rel = clamp((ctx.y - innerY) / innerH, 0.12, 0.42);
      sim.camberOverride = clamp((rel - 0.12) / 0.75 + 0.08, 0.08, 0.38);
      return;
    }
    if (handleId === "dy1") {
      const gridBox = sim._yplusGridBox ?? computeYPlusLayout(outer, true, false).gridBox;
      const gridHeaderH = gridBox.h < 148 ? 22 : gridBox.w < 460 ? 30 : 34;
      const gridPad = gridBox.h < 148 ? 8 : gridBox.w < 460 ? 10 : 12;
      const topInnerY = gridBox.y + gridHeaderH;
      const topInnerH = Math.max(36, gridBox.h - gridHeaderH - gridPad);
      const wallY = topInnerY + topInnerH - 20;
      const cellPx = wallY - ctx.y;
      const maxPx = Math.max(24, topInnerH - 34);
      const t = clamp((cellPx - 12) / Math.max(1, maxPx - 12), 0, 1);
      sim.yLogOverride = -0.3 + t * 3.7;
      return;
    }
    if (handleId === "wake") {
      const wakeBox =
        sim._yplusWakeBox ??
        computeYPlusLayout(outer, true, false).wakeBox!;
      const wakeHeaderH = wakeBox.h < 148 ? 22 : wakeBox.w < 460 ? 30 : 34;
      const wakePad = wakeBox.h < 148 ? 8 : wakeBox.w < 460 ? 10 : 12;
      const botInnerX = wakeBox.x + wakePad;
      const botInnerY = wakeBox.y + wakeHeaderH;
      const botInnerW = Math.max(40, wakeBox.w - wakePad * 2);
      const botInnerH = Math.max(36, wakeBox.h - wakeHeaderH - wakePad);
      sim.wakeMarkerNx = clamp((ctx.x - botInnerX) / botInnerW, 0.22, 0.9);
      sim.wakeMarkerNy = clamp((ctx.y - botInnerY) / botInnerH, 0.2, 0.8);
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "mach");
    const mach = clamp(Number(state.params.mach ?? 0.72), 0.3, 2.6);
    const camber = getEffectiveCamber(state.sim, state.params);
    const re = getReynolds(state.params);
    const outer = insetSafe(safe, 16);

    if (mode === "mach") {
      const nozzle = solveQuasi1DNozzle(mach, camber, 61);
      const evalMach = nozzle.hasShock ? nozzle.shockMach1 : nozzle.throatMach;
      const rh = computeRankineHugoniot(evalMach);
      const showShock = hasLayer(state, "shock");
      const showAcoustic = hasLayer(state, "acoustic");
      const showStateVec = hasLayer(state, "state_vec");

      const inner = drawPanelFrame(
        ctx,
        outer.x,
        outer.y,
        outer.w,
        outer.h,
        "VKI-LS59 Turbine Passage",
        `Ma∞=${mach.toFixed(2)}  Throat Ma=${nozzle.throatMach.toFixed(2)}`,
        (showShock && nozzle.hasShock) || nozzle.throatMach >= 1 ? PALETTE.orange : PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(inner.x, inner.y, inner.w, inner.h);
      ctx.clip();

      // Pressure background gradient aligned to actual shock position (if shock layer visible)
      const hasShock = showShock && nozzle.hasShock && nozzle.shockNx !== null;
      const shockNx = nozzle.shockNx ?? 0.54;
      const shockX = inner.x + shockNx * inner.w;
      const grad = ctx.createLinearGradient(inner.x, 0, inner.x + inner.w, 0);
      if (hasShock) {
        const s0 = clamp(shockNx - 0.015, 0.02, 0.96);
        const s1 = clamp(shockNx + 0.015, s0 + 0.01, 0.98);
        grad.addColorStop(0, "rgba(42, 120, 214, 0.06)");
        grad.addColorStop(s0, "rgba(42, 120, 214, 0.14)");
        grad.addColorStop(s1, "rgba(235, 104, 52, 0.24)");
        grad.addColorStop(1, "rgba(235, 104, 52, 0.08)");
      } else {
        grad.addColorStop(0, "rgba(42, 120, 214, 0.05)");
        grad.addColorStop(0.52, mach >= 1 ? "rgba(235, 104, 52, 0.12)" : "rgba(42, 120, 214, 0.11)");
        grad.addColorStop(1, "rgba(42, 120, 214, 0.04)");
      }
      ctx.fillStyle = grad;
      ctx.fillRect(inner.x, inner.y, inner.w, inner.h);

      // Animated streamlines inside blade passage
      const nStreams = 7;
      for (let s = 0; s < nStreams; s++) {
        const frac = (s + 1) / (nStreams + 1);
        ctx.beginPath();
        for (let i = 0; i <= 50; i++) {
          const nx = i / 50;
          const w = passageWalls(nx, camber, inner);
          const x = inner.x + nx * inner.w;
          const y = lerp(w.yTop + 6, w.yBot - 6, frac);
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = "rgba(42, 120, 214, 0.22)";
        ctx.lineWidth = 1.3;
        ctx.stroke();

        // Advected flow tracer dash along streamline
        const tracerNx = ((state.sim.pulsePhase * 0.35 + s * 0.19) % 1);
        const tw = passageWalls(tracerNx, camber, inner);
        const tx = inner.x + tracerNx * inner.w;
        const ty = lerp(tw.yTop + 6, tw.yBot - 6, frac);
        ctx.fillStyle = PALETTE.blue;
        ctx.beginPath();
        ctx.arc(tx, ty, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw VKI-LS59 solid turbine blade walls (top & bottom)
      const samples = 60;
      ctx.fillStyle = "#e2e8f0";
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2;

      // Top blade
      ctx.beginPath();
      ctx.moveTo(inner.x, inner.y);
      for (let i = 0; i <= samples; i++) {
        const nx = i / samples;
        const w = passageWalls(nx, camber, inner);
        ctx.lineTo(inner.x + nx * inner.w, w.yTop);
      }
      ctx.lineTo(inner.x + inner.w, inner.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Bottom blade
      ctx.beginPath();
      ctx.moveTo(inner.x, inner.y + inner.h);
      for (let i = 0; i <= samples; i++) {
        const nx = i / samples;
        const w = passageWalls(nx, camber, inner);
        ctx.lineTo(inner.x + nx * inner.w, w.yBot);
      }
      ctx.lineTo(inner.x + inner.w, inner.y + inner.h);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Normal shock discontinuity ONLY when shock layer visible & local upstream Mach1 > 1.0
      if (hasShock) {
        const tw = passageWalls(shockNx, camber, inner);
        ctx.save();
        ctx.strokeStyle = PALETTE.orange;
        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(shockX - 2, tw.yTop + 1);
        ctx.quadraticCurveTo(
          shockX + 5,
          0.5 * (tw.yTop + tw.yBot),
          shockX - 2,
          tw.yBot - 1
        );
        ctx.stroke();

        // Crisp glow
        ctx.strokeStyle = "rgba(235, 104, 52, 0.25)";
        ctx.lineWidth = 9;
        ctx.stroke();
        ctx.restore();

        const shockPillY =
          showStateVec && inner.w < 540 ? inner.y + 34 : inner.y + 15;
        drawPillLabel(
          ctx,
          `Normal Shock Ma₁=${rh.mach1.toFixed(2)} → p₂/p₁=${rh.pressureRatio.toFixed(2)}×`,
          inner.x + inner.w - 10,
          shockPillY,
          {
            align: "right",
            color: PALETTE.orange,
            border: PALETTE.orange,
            bounds: { x: inner.x + 4, y: inner.y + 2, w: Math.max(80, inner.w - 8), h: inner.h - 4 }
          }
        );
      }

      // Acoustic Emitter Waves & Mach Cone at emitter position
      const emitterWalls = passageWalls(0.52, camber, inner);
      const emitterX = inner.x + state.sim.emitterNx * inner.w;
      const emitterY = clamp(
        inner.y + state.sim.emitterNy * inner.h,
        emitterWalls.yTop + 14,
        emitterWalls.yBot - 14
      );
      const { probeNx, probeLocalMa, state: probeState } = getProbeConservativeState(
        nozzle,
        (emitterX - inner.x) / inner.w
      );
      const probeRh = computeRankineHugoniot(probeLocalMa);

      if (showAcoustic) {
        const nRings = 5;
        const maxRingAge = 1.6;
        const cSpeedPx = 68;
        for (let rIdx = 0; rIdx < nRings; rIdx++) {
          const age = ((state.sim.pulsePhase * 0.75 + rIdx * (maxRingAge / nRings)) % maxRingAge);
          const radius = age * cSpeedPx;
          const centerX = emitterX + probeLocalMa * radius;
          const alpha = clamp(1 - age / maxRingAge, 0.05, 0.75);
          ctx.save();
          ctx.beginPath();
          ctx.arc(centerX, emitterY, radius, 0, Math.PI * 2);
          ctx.strokeStyle =
            probeLocalMa >= 1
              ? `rgba(235, 104, 52, ${alpha.toFixed(2)})`
              : `rgba(42, 120, 214, ${alpha.toFixed(2)})`;
          ctx.lineWidth = 1.6;
          ctx.stroke();
          ctx.restore();
        }

        // Sweeping Mach cone lines if local Ma > 1
        if (probeRh.isSupersonic) {
          const coneLen = inner.w * 0.45;
          const mu = probeRh.machConeAngleRad;
          const dx = coneLen * Math.cos(mu);
          const dy = coneLen * Math.sin(mu);
          ctx.save();
          ctx.strokeStyle = PALETTE.orange;
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.beginPath();
          ctx.moveTo(emitterX, emitterY);
          ctx.lineTo(emitterX + dx, emitterY - dy);
          ctx.moveTo(emitterX, emitterY);
          ctx.lineTo(emitterX + dx, emitterY + dy);
          ctx.stroke();
          ctx.restore();

          const compactProbe = inner.w < 380;
          drawPillLabel(
            ctx,
            compactProbe
              ? `Probe Ma=${probeLocalMa.toFixed(2)} · μ=${probeRh.machConeAngleDeg.toFixed(1)}°`
              : `Probe Ma=${probeLocalMa.toFixed(2)} · Mach Cone μ = ${probeRh.machConeAngleDeg.toFixed(1)}°`,
            compactProbe ? inner.x + 10 : inner.x + inner.w - 10,
            inner.y + inner.h - 15,
            {
              align: compactProbe ? "left" : "right",
              color: PALETTE.orange,
              border: PALETTE.orange,
              bounds: { x: inner.x + 4, y: inner.y + 2, w: Math.max(80, inner.w - 8), h: inner.h - 4 }
            }
          );
        } else {
          const compactProbe = inner.w < 380;
          drawPillLabel(
            ctx,
            compactProbe
              ? `Probe Ma=${probeLocalMa.toFixed(2)} · Subsonic`
              : `Probe Ma=${probeLocalMa.toFixed(2)} · Subsonic: waves outrun flow upstream`,
            inner.x + 12,
            inner.y + inner.h - 15,
            {
              align: "left",
              color: PALETTE.blue,
              border: PALETTE.blue,
              bounds: { x: inner.x + 4, y: inner.y + 2, w: Math.max(80, inner.w - 8), h: inner.h - 4 }
            }
          );
        }
      }

      // Conservative state callout pill in top-left of passage (gated on state_vec layer)
      if (showStateVec) {
        drawPillLabel(
          ctx,
          `U = [${probeState.rho.toFixed(2)}, ${probeState.rou.toFixed(0)}, ${probeState.rov.toFixed(0)}, ${(probeState.roe / 1e3).toFixed(1)}k]`,
          inner.x + 12,
          inner.y + (inner.w < 460 ? 13 : 16),
          {
            align: "left",
            color: PALETTE.ink,
            border: PALETTE.line,
            bounds: { x: inner.x + 4, y: inner.y + 2, w: Math.max(80, inner.w - 8), h: inner.h - 4 }
          }
        );
      }

      ctx.restore();

      // Draw focused handles on top
      const handles = lab11MachYplus.getHandles!(safe, state);
      const nearThroatOrShock =
        Math.abs(probeNx - 0.52) < 0.14 ||
        (hasShock && Math.abs(probeNx - shockNx) < 0.14);
      for (const h of handles) {
        const flipBelow =
          h.y < inner.y + 38 ||
          (h.id === "emitter" && nearThroatOrShock && h.y < inner.y + inner.h - 46);
        drawDragHandle(ctx, h, {
          hovered: state.hoveredHandle === h.id,
          active: state.activeHandle === h.id,
          accent: h.id === "camber" ? PALETTE.purple : PALETTE.orange,
          labelOffsetY: flipBelow ? 22 : -24,
          bounds: inner
        });
      }
      return;
    }

    // ========================================================================
    // MODE 2: y+ Anisotropic Boundary Layer + Von Karman Wake + Inline νₜ Hist
    // ========================================================================
    const showWake = hasLayer(state, "wake");
    const showNutHist = hasLayer(state, "nut_hist");
    const { gridBox, wakeBox, histBox } = computeYPlusLayout(
      outer,
      showWake,
      showNutHist
    );

    state.sim._yplusGridBox = gridBox;
    state.sim._yplusWakeBox = wakeBox;

    const yMicrons = getEffectiveYMicrons(state.sim, state.params);
    const uInf = mach * 340.3;
    const yp = computeYPlusMetrics({ yMicrons, reynolds: re, uInf });
    const tone = yPlusTone(yp.yPlus);

    // Top Pane (or Full Pane on Step 3): Wall-Normal Boundary Layer Mesh
    const topInner = drawPanelFrame(
      ctx,
      gridBox.x,
      gridBox.y,
      gridBox.w,
      gridBox.h,
      "Near-Wall Mesh & No-Slip u(y)",
      `Δy₁=${yMicrons < 10 ? yMicrons.toFixed(1) : Math.round(yMicrons)}µm · y⁺=${yp.yPlus < 10 ? yp.yPlus.toFixed(2) : Math.round(yp.yPlus)}`,
      tone.color
    );

    const handles = lab11MachYplus.getHandles!(safe, state);
    const dyHandle = handles.find((h) => h.id === "dy1");
    const wakeHandle = handles.find((h) => h.id === "wake");

    ctx.save();
    ctx.beginPath();
    ctx.rect(topInner.x, topInner.y, topInner.w, topInner.h);
    ctx.clip();

    const wallY = topInner.y + topInner.h - 20;
    const yLog = Math.log10(yMicrons);
    const cellPx = dyHandle
      ? Math.max(10, wallY - dyHandle.y)
      : lerp(12, Math.max(24, topInner.h - 34), (yLog + 0.3) / 3.7);

    // Solid hatched no-slip wall
    ctx.fillStyle = "#e2e8f0";
    ctx.fillRect(topInner.x, wallY, topInner.w, topInner.y + topInner.h - wallY);
    ctx.strokeStyle = PALETTE.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(topInner.x, wallY);
    ctx.lineTo(topInner.x + topInner.w, wallY);
    ctx.stroke();

    // Hatch marks
    ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
    ctx.lineWidth = 1;
    for (let hx = topInner.x - 10; hx < topInner.x + topInner.w + 10; hx += 12) {
      ctx.beginPath();
      ctx.moveTo(hx, wallY);
      ctx.lineTo(hx - 10, wallY + 14);
      ctx.stroke();
    }

    // Draw anisotropic boundary-layer cells growing geometrically from cellPx
    const growth = yp.yPlus > 300 ? 1.0 : 1.38; // uniform grid when coarse y+ > 300, stretched when resolved!
    const yLines: number[] = [wallY];
    let curY = wallY;
    let stepH = cellPx;
    while (curY - stepH > topInner.y + 4 && yLines.length < 18) {
      curY -= stepH;
      yLines.push(curY);
      stepH *= growth;
    }

    // Highlight first cell above wall
    ctx.fillStyle = `${tone.color}22`;
    ctx.fillRect(topInner.x, wallY - cellPx, topInner.w, cellPx);

    // Horizontal grid lines
    ctx.strokeStyle = "rgba(15, 23, 42, 0.22)";
    ctx.lineWidth = 1;
    for (let i = 1; i < yLines.length; i++) {
      ctx.beginPath();
      ctx.moveTo(topInner.x, yLines[i]);
      ctx.lineTo(topInner.x + topInner.w, yLines[i]);
      ctx.stroke();
    }
    // Vertical grid lines (high aspect ratio near wall!)
    const colW = Math.max(40, topInner.w / 8);
    for (let vx = topInner.x + colW; vx < topInner.x + topInner.w; vx += colW) {
      ctx.beginPath();
      ctx.moveTo(vx, topInner.y + 4);
      ctx.lineTo(vx, wallY);
      ctx.stroke();
    }

    // Boundary-layer velocity profile curve u(y) on right half
    const profX0 = topInner.x + topInner.w * 0.56;
    const profMaxW = topInner.w * 0.34;
    ctx.beginPath();
    ctx.moveTo(profX0, wallY);
    const blTopPad = topInner.h < 120 ? 18 : 26;
    const blHeight = Math.max(24, wallY - topInner.y - blTopPad);
    for (let i = 0; i <= 32; i++) {
      const f = i / 32;
      const py = wallY - f * blHeight;
      const localYp = Math.max(0.1, f * 350);
      const uFrac = clamp(lawOfTheWallUPlus(localYp) / 19.5, 0, 1);
      ctx.lineTo(profX0 + uFrac * profMaxW, py);
    }
    ctx.strokeStyle = PALETTE.blue;
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Velocity arrows along profile
    for (let i = 1; i <= 4; i++) {
      const f = i / 4.5;
      const py = wallY - f * blHeight;
      const uFrac = clamp(lawOfTheWallUPlus(f * 350) / 19.5, 0, 1);
      drawArrow(ctx, profX0, py, profX0 + uFrac * profMaxW, py, {
        color: PALETTE.blue,
        lineWidth: 1.4,
        headLen: 5.5
      });
    }
    ctx.font = "600 9.5px ui-monospace, monospace";
    ctx.fillStyle = PALETTE.blue;
    ctx.textAlign = "right";
    ctx.fillText("u(y)", profX0 + profMaxW, Math.max(topInner.y + 11, wallY - blHeight - 4));

    // Aspect ratio & status badge
    const aspect = colW / Math.max(1, cellPx);
    const isNarrowY = topInner.w < 360;
    const aspectStr =
      yp.yPlus > 300
        ? isNarrowY
          ? "1× unif."
          : "1× uniform (skips BL!)"
        : isNarrowY
        ? `${Math.round(clamp(aspect * 12, 25, 800))}×`
        : `${Math.round(clamp(aspect * 12, 25, 800))}× aspect stretching`;
    const shortToneLabel =
      isNarrowY && yp.yPlus <= 1.0
        ? "Resolved (y+≤1)"
        : isNarrowY && yp.yPlus > 300
        ? "Uniform Fail"
        : tone.label;
    drawPillLabel(ctx, `${shortToneLabel} · ${aspectStr}`, topInner.x + 6, topInner.y + 12, {
      align: "left",
      color: tone.color,
      border: `${tone.color}66`,
      maxWidth: Math.max(80, topInner.w - 48),
      bounds: { x: topInner.x + 2, y: topInner.y + 2, w: topInner.w - 4, h: topInner.h - 4 }
    });
    drawPillLabel(ctx, "No-Slip Wall (u = 0)", topInner.x + topInner.w - 6, wallY + 10, {
      align: "right",
      color: PALETTE.ink,
      border: PALETTE.line,
      font: "600 9px ui-monospace, monospace",
      padX: 6,
      padY: 2,
      bounds: { x: topInner.x + 2, y: topInner.y + 2, w: topInner.w - 4, h: topInner.h - 4 }
    });

    ctx.restore();

    // Bottom Left (or Full Bottom): Von Karman Vortex Street
    if (wakeBox) {
      const botInner = drawPanelFrame(
        ctx,
        wakeBox.x,
        wakeBox.y,
        wakeBox.w,
        wakeBox.h,
        "Von Kármán Vortex Wake",
        `St = ${yp.strouhal.toFixed(3)} · f = ${Math.round(yp.sheddingHz)} Hz`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(botInner.x, botInner.y, botInner.w, botInner.h);
      ctx.clip();

      const cylX = botInner.x + botInner.w * 0.14;
      const cylY = botInner.cy;
      const cylR = clamp(botInner.h * 0.16, 8, 20);

      // Draw alternating shed vortices behind cylinder
      const numPairs = 5;
      const speedPx = 56;
      const wavelength = Math.max(32, (botInner.w * 0.72) / numPairs);
      const phaseShift = (state.sim.pulsePhase * speedPx * (yp.strouhal / 0.2)) % wavelength;

      for (let k = 0; k < numPairs * 2; k++) {
        const sign = k % 2 === 0 ? 1 : -1;
        const vx = cylX + cylR + 14 + k * (wavelength * 0.5) + phaseShift * 0.5;
        if (vx > botInner.x + botInner.w + 20) continue;
        const distRatio = clamp((vx - cylX) / (botInner.w * 0.8), 0, 1);
        const vy = cylY + sign * cylR * (0.75 + distRatio * 0.65);
        const vr = cylR * (0.85 + distRatio * 0.65);

        ctx.save();
        ctx.beginPath();
        ctx.arc(vx, vy, vr, 0, Math.PI * 2);
        ctx.fillStyle =
          sign > 0 ? "rgba(42, 120, 214, 0.16)" : "rgba(235, 104, 52, 0.16)";
        ctx.fill();
        ctx.strokeStyle = sign > 0 ? PALETTE.blue : PALETTE.orange;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();

        // Swirl arrow inside vortex
        const ang = (state.sim.pulsePhase * 3.0 * sign) % (Math.PI * 2);
        ctx.fillStyle = sign > 0 ? PALETTE.blue : PALETTE.orange;
        ctx.beginPath();
        ctx.arc(
          vx + Math.cos(ang) * vr * 0.55,
          vy + Math.sin(ang) * vr * 0.55,
          2.3,
          0,
          Math.PI * 2
        );
        ctx.fill();
      }

      // Wake oscillating centerline
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const f = i / 48;
        const wx = cylX + cylR + f * (botInner.w * 0.82);
        const wy =
          cylY +
          Math.sin((wx - cylX) * 0.08 - state.sim.pulsePhase * 3.4) *
            cylR *
            0.95 *
            Math.min(1, f * 2.2);
        if (i === 0) ctx.moveTo(wx, wy);
        else ctx.lineTo(wx, wy);
      }
      ctx.strokeStyle = "rgba(98, 80, 214, 0.45)";
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Cylinder obstacle
      drawRoundedBox(
        ctx,
        cylX - cylR,
        cylY - cylR,
        cylR * 2,
        cylR * 2,
        cylR,
        { fill: "#334155", stroke: PALETTE.ink, lineWidth: 2 }
      );

      const wx = wakeHandle ? wakeHandle.x : botInner.x + state.sim.wakeMarkerNx * botInner.w;
      const wy = wakeHandle ? wakeHandle.y : botInner.y + state.sim.wakeMarkerNy * botInner.h;
      const relX = wx - cylX;
      const relY = wy - cylY;
      const wakeEnvelope = Math.exp(-Math.pow(relY / (cylR * 2.4), 2));
      const localOsc = Math.sin(relX * 0.08 - state.sim.pulsePhase * 3.4) * wakeEnvelope;
      const wakeReadout = `ω ≈ ${(localOsc * 1.4).toFixed(2)} s⁻¹ · St=${yp.strouhal.toFixed(3)}`;
      drawDashedLeader(ctx, cylX + cylR, cylY, wx, wy, PALETTE.purple);
      drawPillLabel(ctx, wakeReadout, botInner.x + botInner.w - 6, botInner.y + 12, {
        align: "right",
        color: PALETTE.purple,
        border: `${PALETTE.purple}55`,
        bounds: { x: botInner.x + 2, y: botInner.y + 2, w: botInner.w - 4, h: botInner.h - 4 }
      });

      ctx.restore();
    }

    // Bottom Right (Step 4 & Sandbox): Promoted Log-Binned SA νₜ vs ρE Histogram
    if (histBox) {
      const prof = computeNutVsRoeProfile(re);
      const histInner = drawPanelFrame(
        ctx,
        histBox.x,
        histBox.y,
        histBox.w,
        histBox.h,
        "SA νₜ vs ρE (Log-Binned)",
        `max ${prof.nutMaxRatio.toFixed(0)}ν`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(histInner.x, histInner.y, histInner.w, histInner.h);
      ctx.clip();

      const pillsH = drawPillRow(
        ctx,
        [
          { text: "ρE (bounded)", color: PALETTE.blue, border: `${PALETTE.blue}55` },
          { text: "νₜ heavy-tail", color: PALETTE.orange, border: `${PALETTE.orange}55` }
        ],
        histInner.x + 6,
        histInner.y + 10,
        Math.max(40, histInner.w - 12),
        { align: "left", gapX: 5, rowH: 18 }
      );

      const hPadL = 30;
      const hPadR = 10;
      const hPadT = Math.max(22, pillsH + 6);
      const hPadB = 26;
      const hpw = Math.max(40, histInner.w - hPadL - hPadR);
      const hph = Math.max(22, histInner.h - hPadT - hPadB);
      const baseY = histInner.y + hPadT + hph;
      const bw = hpw / prof.bins.length;
      const maxShare = 0.45;

      // Baseline & Y-axis % ticks (0% and 45%)
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(histInner.x + hPadL, baseY);
      ctx.lineTo(histInner.x + hPadL + hpw, baseY);
      ctx.stroke();

      ctx.font = "500 8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("0%", histInner.x + hPadL - 4, baseY);
      ctx.fillText("45%", histInner.x + hPadL - 4, histInner.y + hPadT);

      for (let i = 0; i < prof.bins.length; i++) {
        const bx = histInner.x + hPadL + i * bw;
        const hRoe = clamp(prof.roeShare[i] / maxShare, 0, 1) * hph;
        const hNut = clamp(prof.nutShare[i] / maxShare, 0, 1) * hph;
        ctx.fillStyle = "rgba(42, 120, 214, 0.80)";
        ctx.fillRect(bx + 1, baseY - hRoe, Math.max(2, bw * 0.42), hRoe);
        ctx.fillStyle = "rgba(235, 104, 52, 0.88)";
        ctx.fillRect(bx + bw * 0.48, baseY - hNut, Math.max(2, bw * 0.42), hNut);
      }

      ctx.font = "500 8.5px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.sub;
      ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left";
      ctx.fillText("10⁻⁶", histInner.x + hPadL, baseY + 11);
      ctx.textAlign = "center";
      ctx.fillText("10⁻⁴ m²/s", histInner.x + hPadL + hpw * 0.5, baseY + 11);
      ctx.textAlign = "right";
      ctx.fillText("10⁻²", histInner.x + hPadL + hpw, baseY + 11);

      ctx.font = "500 8px ui-monospace, monospace";
      ctx.fillStyle = PALETTE.mute;
      ctx.textAlign = "center";
      ctx.fillText(
        "x: νₜ log [10⁻⁶..10⁻²] vs ρE norm [0..1]",
        histInner.x + hPadL + hpw * 0.5,
        histInner.y + histInner.h - 3
      );

      ctx.restore();
    }

    if (dyHandle) {
      drawDragHandle(ctx, dyHandle, {
        hovered: state.hoveredHandle === dyHandle.id,
        active: state.activeHandle === dyHandle.id,
        accent: tone.color,
        labelOffsetY: dyHandle.y < topInner.y + 34 ? 22 : -22,
        bounds: topInner
      });
    }
    if (wakeHandle && wakeBox) {
      drawDragHandle(ctx, wakeHandle, {
        hovered: state.hoveredHandle === wakeHandle.id,
        active: state.activeHandle === wakeHandle.id,
        accent: PALETTE.purple,
        labelOffsetY: wakeHandle.y < wakeBox.y + 66 ? 22 : -22,
        bounds: wakeBox
      });
    }
  },
  Inspector: Lab11Inspector
};
