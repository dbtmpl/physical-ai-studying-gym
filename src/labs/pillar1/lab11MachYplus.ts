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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Mach & y+",
      body: "Imagine standing beside a jet engine while hot exhaust gas squeezes between curved metal turbine blades at hundreds of meters per second. In this lab, you will explore how fast-moving air communicates through sound waves, snaps into shock waves, and drags against solid metal walls. You will see why matching the Mach number and near-wall mesh spacing ($y^+$) determines whether a flow calculation predicts reality or misses stall.",
      callout: "Compressible conservation laws, Rankine-Hugoniot throat shocks, anisotropic y+ boundary layers, and Von Kármán wakes.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-turbine-blade",
      kicker: "Turbine Aerodynamics",
      title: "Three Questions Every Turbine-Blade Engineer Must Answer",
      body: "On screen right now is a 2D slice of one curved blade passage. Light-blue streamlines and moving tracer dots flow from left to right between the solid gray upper and lower walls, pinching into a narrow **throat** before widening again. Because steady flow cannot create or destroy mass, the mass flow rate stays constant at every vertical slice. Packing that rule into symbols gives $\\dot{m} = \\rho U A$, where $\\rho$ is gas density ($\\text{kg/m}^3$), $U$ is local speed ($\\text{m/s}$), and $A$ is passage area ($\\text{m}^2$). As a quick gut check, if density barely changes and the throat cuts area $A$ in half, the air must double its speed $U$ to keep $\\dot{m}$ constant.\n\nBefore shaping a single turbine blade, engineers must answer three physical questions. First, can pressure signals swim upstream to warn approaching air that a narrow throat lies ahead? Second, where do abrupt shock waves form and jump static pressure across a razor-thin front? Third, how thin must simulation cells be right against the metal surface to capture friction drag accurately? Over the next five slides, we unpack each physical regime one visual layer at a time.",
      callout: "Streamlines squeeze together as the curved turbine walls pinch the passage into a narrow throat near the middle of the channel.",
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
      body: "Slide 1 showed air squeezing through the curved turbine passage. Now let us ask a simple question: how does approaching air even know that a narrow throat lies ahead?\n\nPicture tossing pebbles into a slow stream. Each pebble sends out an expanding circular ripple. In air, any tiny pressure bump launches a sound ripple moving outward at the **speed of sound** $a$, which is about `340` meters per second at sea level. To compare how fast the stream moves against how fast pressure warnings spread, aerodynamicists take their ratio, $\\mathrm{Ma} = U / a$, where $U$ is local air speed. That ratio is called the **Mach number**. Quick gut check: in still air ($U = 0$), $\\mathrm{Ma} = 0$ and circles stay centered; at $\\mathrm{Ma} = 0.5$, the ripples still outrun the wind in every direction.\n\nLook at the pulsing blue circles expanding around the probe on screen right now. Because the incoming air is slower than sound (**subsonic**, $\\mathrm{Ma} < 1$), every ripple swims both downstream and upstream. Physicists call this two-way communication **elliptic** coupling. Downstream walls can warn oncoming air early, letting streamlines bend smoothly before reaching the throat. Next, we see what breaks once air outruns its own sound waves.",
      callout: "In subsonic flow (Ma < 1), blue sound rings outrun the stream and carry pressure warnings upstream in every direction.",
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
      body: "Slide 2 showed subsonic sound rings swimming upstream to warn incoming air. Now picture tossing pebbles into a river rushing faster than the ripples can expand backward.\n\nThat is **supersonic** flow ($\\mathrm{Ma} > 1$). Sound ripples still grow outward at speed $a$, yet the fast stream sweeps every circle downstream before it can move upstream. Just like the V-shaped wake trailing a speedboat, those overlapping ripples pile along a sharp orange boundary called a **Mach cone**. Its half-angle $\\mu$ obeys $\\sin\\mu = 1 / \\mathrm{Ma}$. Quick gut check: right at $\\mathrm{Ma} = 1$, $\\sin\\mu = 1$ gives a flat $90^\\circ$ wall; at $\\mathrm{Ma} = 2$, $\\sin\\mu = 0.5$ folds the cone sharply back to $30^\\circ$. Upstream air receives zero warning until it crosses the cone, flipping the physics from two-way elliptic reach to one-way **hyperbolic** propagation.\n\nWhy does this flip matter? Supersonic air cannot adjust gently, so pressure and density can jump abruptly across razor-thin fronts. To track sharp jumps without losing mass or energy, compressible solvers evolve the top-left **conservative state vector** $U = [\\rho, \\rho u, \\rho v, \\rho E]$. Its four entries track mass density $\\rho$, horizontal and vertical momentum per volume ($\\rho u$ and $\\rho v$, using velocity components $u, v$), and total energy per volume $\\rho E$. Next, we watch a pinched throat trigger a standing shock.",
      callout: "Above Mach 1, sound ripples sweep strictly downstream inside the orange Mach cone while the top-left readout tracks conservative state U.",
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
      body: "Slide 3 showed supersonic air sweeping sound waves strictly downstream. Now we test what happens when subsonic air enters a tightly pinched turbine passage.\n\nEveryday water-pipe intuition says squeezing a nozzle speeds fluid up, and widening it slows fluid smoothly back down. Compressible gas breaks that rule once the narrowest **throat** accelerates all the way to $\\mathrm{Ma} = 1$. At that instant, the passage is **choked**: no downstream pressure dip can signal upstream past the sonic throat, so mass flow hits its physical ceiling. This geometry mirrors the **VKI-LS59** turbine cascade, a classic von Karman Institute test blade.\n\nPast the choked throat, the widening exit pushes air above $\\mathrm{Ma} = 1$ until downstream back-pressure forces it to snap abruptly back to subsonic speed across the orange **normal shock**. This shock is real fluid physics, not a solver glitch. Across the jump from upstream state $1$ to downstream state $2$, **Rankine-Hugoniot** conservation locks mass, momentum, and total energy. Static pressure leaps ($p_2 / p_1 > 1$), yet unlike smooth reversible (**isentropic**) flow, real shock compression creates entropy and wastes usable **stagnation pressure** ($p_{02} < p_{01}$). Next, we zoom straight onto the solid metal wall where friction takes over.",
      callout: "Pinching the VKI-LS59 throat chokes the flow at Mach 1 and triggers a real orange normal shock that jumps static pressure while losing stagnation pressure.",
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
      body: "Slides 1 through 4 followed fast air rushing through the open channel. Now zoom microscopically onto the solid metal blade surface at the bottom of the screen.\n\nHave you ever noticed why dust clings to a spinning ceiling fan? Real air is sticky: molecules touching a solid surface lock to exact zero speed ($u = 0$), a physical law called the **no-slip condition**. Within microns above the hatched wall, air accelerates steeply along the blue **velocity profile** $u(y)$, carving out a hair-thin **boundary layer**.\n\nHow thin that layer gets depends on the **Reynolds number** $\\mathrm{Re} = U L / \\nu$, which compares fluid inertia (speed $U$ times blade length $L$) against kinematic viscosity $\\nu$. At flight Reynolds numbers above one million, wall shear stress $\\tau_w$ crushes the layer to micrometers. To measure height in natural friction units, engineers define **friction velocity** $u_\\tau = \\sqrt{\\tau_w / \\rho}$ and dimensionless **wall units** $y^+ = y u_\\tau / \\nu$. Quick gut check: $y^+ = 0$ sits right on the metal, and $y^+ \\le 1$ sits inside the sticky sublayer. Resolving $y^+ \\le 1$ demands green cells stretched `25` to `800` times wider than tall. Coarse cubic cells are a pure discretization artifact that vaults over the layer and ruins drag. Next, we watch boundary layers peel off behind a blunt obstacle.",
      callout: "Green stretched wall cells capture the steep blue u(y) velocity rise at y+ <= 1, whereas coarse uniform cells skip the boundary layer entirely.",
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
      body: "Slide 5 zoomed into an attached boundary layer hugging a smooth wall. Now look at the lower panel showing air streaming past a blunt cylinder or thick blade trailing edge.\n\nHave you ever heard power lines hum in a steady wind or watched a flag whip back and forth? Because a blunt body curves away steeply, slow near-wall air cannot stay glued around the back. Instead, boundary layers peel off alternately from top and bottom and roll into a rhythmic street of spinning orange and blue eddies called a **Von Karman vortex street**.\n\nEach shedding eddy nudges the obstacle sideways, making chimneys sway and turbine blades vibrate under fatigue loads. Across a wide range of wind speeds $U_\\infty$ and diameters $D$, the shedding frequency $f$ obeys a nearly constant dimensionless **Strouhal number** $\\mathrm{St} = f D / U_\\infty \\approx 0.20$. Quick gut check: double the wind speed $U_\\infty$ on the same wire, and the humming frequency $f$ roughly doubles to keep $\\mathrm{St}$ near `0.20`. Unlike a mesh artifact, this unsteady wake is genuine fluid physics every solver must respect. Next, you take the controls to test shocks, wall meshes, and wakes directly.",
      callout: "Alternating orange and blue eddies shed periodically behind the blunt cylinder near Strouhal number St ~ 0.20.",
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
      body: "In Slides 2 and 3, you saw how the speed of sound $a$ (about `340` m/s at sea level) controls how far pressure warnings travel inside a turbine passage. Right now the inflow starts gently subsonic ($\\mathrm{Ma}_\\infty = 0.55$). Pulsing blue sound rings outrun the stream ahead of the **Mach Probe**, while the top-left readout tracks the conservative state vector $U = [\\rho, \\rho u, \\rho v, \\rho E]$.\n\nA student watches those upstream rings and claims that faster air only squeezes them closer together, so a downstream blade bump can always send at least a faint pressure warning upstream. Test that claim by exploring the inflow regime until upstream acoustic warning disappears completely. Drag the **Mach Probe** along the channel to compare local Mach number and conservative state $U$.",
      tryPrompt:
        "Falsify the always-upstream-warning conjecture by finding an inflow regime where pressure ripples no longer propagate ahead of the Mach Probe, and move the probe along the passage.",
      presetPatch: { mode: "mach", mach: 0.55, camber: 0.18, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["mach"],
      visibleLayers: ["passage", "acoustic", "state_vec"],
      focusHandles: ["emitter"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.56, ny: 0.50 },
      goal: {
        prompt: "Falsify the always-upstream-warning claim by reaching a regime where acoustic ripples fold strictly behind the probe.",
        hint: "In $\\mathrm{Ma} = U / a$, what happens to the upstream wave speed $U - a$ once flow speed $U$ outruns the speed of sound $a$?",
        check: (_sim, params) => Number(params.mach ?? 0.55) >= 1.35,
        progressText: (sim, params) => {
          const ma = Number(params.mach ?? 0.55);
          const localMa = getProbeLocalMach(sim as MachYPlusSim, params);
          const regime =
            ma >= 1.35 ? "Firmly supersonic" : ma >= 1.0 ? "Sonic cone forming" : "Subsonic";
          return `Ma∞ = ${ma.toFixed(2)} (${regime}) · Probe Ma = ${localMa.toFixed(2)}`;
        }
      },
      whyExplanation:
        "You just refuted the always-upstream-warning claim by crossing the elliptic-to-hyperbolic boundary at Ma = 1. Below sound speed, backward-traveling acoustic waves move at u - a < 0 and warn oncoming air smoothly ahead of obstacles. Above Ma = 1, both wave speeds u - a and u + a point strictly downstream, trapping all pressure signals inside an orange Mach cone of half-angle sin(mu) = 1/Ma. That physical causality forces compressible CFD solvers to replace symmetric centered stencils with directional upwind fluxes, trading crisp shock capture against careful control of numerical smearing in smooth shear layers.",
      takeaway:
        "Crossing Ma = 1 flips acoustic communication from two-way elliptic reach to strictly downstream hyperbolic propagation inside a Mach cone.",
      formalization: {
        label: "Mach Cone & Conservative State Vector",
        formula:
          "\\sin\\mu = \\frac{a}{U} = \\frac{1}{\\mathrm{Ma}}, \\quad U = [\\rho,\\;\\rho u,\\;\\rho v,\\;\\rho E]^\\top",
        note:
          "Compressible Navier-Stokes evolves conservative mass, momentum, and total energy $U$, closed by ideal-gas pressure $p = (\\gamma - 1)(\\rho E - \\frac{1}{2}\\rho|\\mathbf{u}|^2)$ and sound speed $a = \\sqrt{\\gamma R T}$.",
        citations: ["anderson2010"]
      }
    },
    {
      id: "mach-shocks",
      title: "When Squeezing Slows Flow Down",
      body: "Step 1 showed that crossing $\\mathrm{Ma} = 1$ traps acoustic warnings strictly downstream. Right now on screen, subsonic air ($\\mathrm{Ma}_\\infty = 0.72$) enters a mildly curved VKI-LS59 turbine passage with no shock wave present. It speeds up through the throat and slows back down smoothly in the widening exit.\n\nAn engineer trained on water pipes claims that as long as air enters subsonically ($\\mathrm{Ma}_\\infty < 1$), smoothly reshaping the throat can never trigger supersonic flow, abrupt shock jumps, or irreversible stagnation-pressure loss. Falsify that claim by finding a passage state that produces a standing normal shock with static pressure jump $p_2 / p_1 \\ge 2.0$. Then test how a supersonic inflow behaves in the same converging throat.",
      tryPrompt:
        "Falsify the smooth-subsonic-recovery claim by establishing a standing normal shock whose static pressure jump reaches at least $2.0\\times$ across the front.",
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.24, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["mach", "camber"],
      visibleLayers: ["passage", "acoustic", "shock", "state_vec"],
      focusHandles: ["camber", "emitter"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.55, ny: 0.50 },
      goal: {
        prompt: "Falsify the shock-free claim by producing a standing normal shock with static pressure jump $p_2 / p_1 \\ge 2.0$.",
        hint: "If subsonic inflow accelerates inside a shrinking throat area $A$, what occurs in the diverging exit once the minimum area chokes at $\\mathrm{Ma} = 1$?",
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
            ? `Shock p₂/p₁ = ${nozzle.shockPressureJump.toFixed(2)}× (Post-shock Ma₂ = ${computeRankineHugoniot(nozzle.shockMach1).mach2.toFixed(2)})`
            : `No shock yet (Throat Ma = ${nozzle.throatMach.toFixed(2)})`;
        }
      },
      whyExplanation:
        "You just falsified the shock-free pipe intuition using the quasi-1D Area-Mach law (Ma^2 - 1) dU/U = dA/A. Narrowing the passage drove subsonic inflow to sonic choking (Ma = 1) at the throat, flipping the sign of (Ma^2 - 1). Past the throat, the widening exit accelerated gas past Mach 1 until downstream back-pressure forced a real Rankine-Hugoniot normal shock with p2/p1 >= 2.0. That physical discontinuity creates entropy and sacrifices usable stagnation pressure (p02 < p01), creating a core turbine-design tradeoff between higher blade turning and shock-induced drag or separation.",
      microCheck: {
        question:
          "A student sees subsonic air speed up inside a converging nozzle and claims that a supersonic jet ($\\mathrm{Ma} = 2.0$) entering the same narrowing throat will accelerate even faster by mass conservation. What is the flaw in their claim?",
        options: [
          "In the Area-Mach relation $(\\mathrm{Ma}^2 - 1)\\,dU/U = dA/A$, the factor $(\\mathrm{Ma}^2 - 1)$ turns positive above Mach 1, so shrinking area ($dA < 0$) forces $dU < 0$ and decelerates the jet toward $\\mathrm{Ma} = 1$",
          "Supersonic gas behaves as an incompressible liquid whose density stays strictly constant, so velocity must remain frozen inside any converging throat",
          "Because acoustic waves move faster than the stream at $\\mathrm{Ma} = 2.0$, downstream walls accelerate the jet before it even enters the throat",
          "Stagnation temperature drops to zero inside a converging throat whenever $\\mathrm{Ma} > 1$, halting the flow immediately"
        ],
        correctIndex: 0,
        hint: "Evaluate the sign of $(\\mathrm{Ma}^2 - 1)$ in $(\\mathrm{Ma}^2 - 1)\\,dU/U = dA/A$ when $\\mathrm{Ma} = 2.0$ and $dA < 0$: must $dU$ be positive or negative?",
        explanation:
          "From Area-Mach conservation, $dU / U = (dA / A) / (\\mathrm{Ma}^2 - 1)$. Above Mach 1, density rises faster under compression than area shrinks, making the denominator positive while $dA < 0$ in a converging passage and forcing $dU < 0$ so supersonic flow decelerates toward Mach 1."
      },
      takeaway:
        "Area-Mach conservation flips sign at Ma = 1: narrowing walls accelerate subsonic air into choked shocks yet decelerate supersonic jets.",
      formalization: {
        label: "Rankine-Hugoniot Normal Shock Jumps",
        formula:
          "\\frac{p_2}{p_1} = 1 + \\frac{2\\gamma}{\\gamma+1}(\\mathrm{Ma}_1^2 - 1), \\qquad \\mathrm{Ma}_2^2 = \\frac{1 + \\frac{\\gamma-1}{2}\\mathrm{Ma}_1^2}{\\gamma \\mathrm{Ma}_1^2 - \\frac{\\gamma-1}{2}}",
        note:
          "Across a standing normal shock ($\\mathrm{Ma}_1 > 1$), mass, momentum, and total enthalpy are conserved while static pressure jumps and stagnation pressure $p_{02} < p_{01}$ drops irreversibly.",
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
          title: "From Mid-Passage Shocks to Wall Friction Units (y+ and u+)",
          body: "Steps 1 and 2 tracked fast compressible flow through the open passage, where wall friction barely acts. Now we switch views onto the solid metal wall, where air locks to zero speed ($u = 0$) and climbs steeply across a hair-thin layer.\n\nDifferent wings, pipes, and turbine blades have wildly different sizes and speeds, so raw meters are hard to compare. To unify them, fluid physicists rescale distance and speed using wall shear stress $\\tau_w$, density $\\rho$, and kinematic viscosity $\\nu$. First comes **friction velocity** $u_\\tau = \\sqrt{\\tau_w / \\rho}$, giving dimensionless wall distance $y^+ = y u_\\tau / \\nu$ and scaled speed $u^+ = u / u_\\tau$.\n\nRemarkably, smooth turbulent walls across all of engineering collapse onto one universal curve called the **Law of the Wall**. Closest to the metal sits a linear **viscous sublayer** ($u^+ = y^+$ for $y^+ \\le 5$, a neat gut check where $y^+ = 1$ gives $u^+ = 1$). Above it sits a **buffer layer** ($5 < y^+ < 30$), followed by a **log-law region** ($u^+ = (1/\\kappa)\\ln y^+ + B$ with $\\kappa = 0.41$ and $B = 5.2$ for $y^+ \\ge 30$). Next, we map these regions onto actual mesh cells stacked above the blade.",
          callout: "Dimensionless wall units y+ and u+ collapse near-wall velocity profiles across wings, pipes, and turbine blades onto one universal curve.",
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
          title: "Anisotropic Wall Inflation Cells vs. Uniform Voxel Grids",
          body: "The previous bridge collapsed near-wall turbulence onto the universal Law of the Wall in dimensionless $(y^+, u^+)$ units. On screen now, we see how physical mesh cells sit directly over that velocity gradient. Along the bottom lies the hatched solid blade surface, above it sit stacked grid layers starting at **first cell height** $\\Delta y_1$, and on the right blue arrows trace physical speed $u(y)$ rising steeply from $u = 0$.\n\nWhy does cell shape matter so much here? Wall friction $\\tau_w = \\mu (\\partial u / \\partial y)|_{y=0}$ depends on the steep velocity slope right inside $y^+ \\le 1$. Filling the entire open sky with micron-sized cubes would require trillions of cells. Instead, aerospace meshes use **anisotropic** green cells stretched `25` to `800` times wider along the stream than tall normal to the wall. If a coarse uniform voxel grid skips that stretching, the first cell center vaults past both the viscous and log-law zones ($y^+ > 300$), a severe discretization artifact that ruins drag. Next, you test how easily uniform spacing loses the boundary layer.",
          callout: "Compare the stacked first-cell height directly against the steep blue u(y) velocity arrows rising from the hatched metal wall.",
          presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.54 }
        }
      ],
      body: "The previous bridges established how wall units $y^+ = y u_\\tau / \\nu$ govern near-wall resolution. Right now the mesh starts in the ideal **wall-resolved** regime. Micron-thin green stretched cells sit tucked inside $y^+ \\le 1$, sampling the steep blue $u(y)$ slope directly at the hatched metal surface.\n\nA simulation team wants to skip stretched prism meshing on a flight-scale blade. They argue that a millimeter-scale uniform cell is still tiny compared to the blade chord and should stay safely inside the log-law layer ($y^+ \\le 300$). Test that claim by exploring first-cell height or Reynolds number until you expose the red **Uniform Grid Failure** regime ($y^+ > 300$).",
      tryPrompt:
        "Falsify the uniform-voxel claim by finding a wall-cell spacing or Reynolds-number regime where the first cell vaults completely past the log-law ceiling into red Uniform Grid Failure.",
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["yLog", "reynoldsExp"],
      visibleLayers: ["bl_grid"],
      focusHandles: ["dy1"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.55 },
      goal: {
        prompt: "Falsify the coarse uniform-grid claim by reaching the red Uniform Grid Failure regime ($y^+ > 300$).",
        hint: "In $y^+ = \\Delta y_1\\,u_\\tau / \\nu$, how do larger wall spacing $\\Delta y_1$ and higher Reynolds number (which raises friction velocity $u_\\tau$) move the first cell relative to the $y^+ = 300$ ceiling?",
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
          const tone = yPlusTone(yp.yPlus);
          return `Δy₁ = ${dyLabel} · y⁺ = ${yp.yPlus < 10 ? yp.yPlus.toFixed(2) : Math.round(yp.yPlus)} (${tone.label})`;
        }
      },
      whyExplanation:
        "You just refuted the millimeter-voxel claim and exposed the exact discretization failure behind uniform grids at flight Reynolds numbers. Because the viscous length scale nu/u_tau shrinks roughly as Re^(-0.9), pushing the first cell above y+ = 300 places its center out in the free stream above both the viscous sublayer and log-law layer, blinding the solver to wall shear and stall onset. Engineers face a sharp tradeoff: resolving y+ <= 1 with 25x to 800x stretched prism cells maximizes drag accuracy yet stiffens linear solves, whereas log-law wall functions at 30 <= y+ <= 300 cut mesh size at the cost of accuracy under strong adverse pressure gradients.",
      takeaway:
        "Capturing true wall friction at flight Reynolds numbers demands micron-thin stretched cells at y+ <= 1 that isotropic uniform grids skip completely.",
      formalization: {
        label: "Wall Units y+ & Law of the Wall",
        formula:
          "y^+ = \\frac{y\\,u_\\tau}{\\nu}, \\qquad u^+(y^+) \\approx \\begin{cases} y^+ & y^+ \\le 5 \\\\ \\frac{1}{0.41}\\ln y^+ + 5.2 & y^+ \\ge 30 \\end{cases}",
        note:
          "Inside the viscous sublayer ($y^+ \\le 5$), molecular shear dominates; resolving $y^+ \\le 1$ requires micron-thin first cells at $\\mathrm{Re} > 10^6$.",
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
          title: "Summarizing Turbulent Mixing With Eddy Viscosity and Log Bins",
          body: "Step 3 focused on smooth attached wall flow, yet air behind blunt bodies breaks into chaotic eddies too costly to track one by one. Industrial **RANS** (Reynolds-Averaged Navier-Stokes) solvers such as **Spalart-Allmaras (SA)** average out fast fluctuations and pack their extra momentum mixing into one effective **eddy viscosity** $\\nu_t$. Engineers report it in $\\text{m}^2/\\text{s}$ or as the dimensionless ratio $\\nu_t / \\nu$ against molecular viscosity $\\nu$.\n\nLook at the bottom-right histogram. Its horizontal axis uses **logarithmic bins**, where each bucket multiplies by ten from `10^-6` to `10^-2` square meters per second. Smooth total energy $\\rho E$ (blue) clusters tightly in a narrow band. By contrast, eddy viscosity $\\nu_t$ (orange) sits near zero in quiet outer air yet spikes hundreds to thousands of times higher inside turbulent wakes. On a linear chart, almost every quiet cell would mash against zero, hiding that four-decade **heavy-tailed** spread. Next, you test how this wake and its eddy-viscosity tail respond across positions and Reynolds numbers.",
          callout: "Logarithmic bins reveal the four-decade heavy tail of eddy viscosity νt alongside smooth, tightly clustered total energy ρE.",
          presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid", "wake", "nut_hist"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "The previous bridge contrasted tightly bounded total energy $\\rho E$ (blue) against multi-decade Spalart-Allmaras eddy viscosity $\\nu_t$ (orange). On screen now, the wall mesh sits above the shedding **Von Karman vortex street** (oscillating near $\\mathrm{St} = f D / U_\\infty \\approx 0.20$) and the log-binned histogram comparing $\\rho E$ against $\\nu_t$.\n\nAn ML engineer sees the narrow blue $\\rho E$ distribution and assumes eddy viscosity $\\nu_t$ behaves just as smoothly across wake positions and Reynolds numbers, claiming one linear scale fits both fields. Test that assumption by probing a fresh region of the shedding wake or shifting the Reynolds-number regime, and watch how peak $\\nu_t / \\nu$ and wake structure respond.",
      tryPrompt:
        "Test the uniform-scale assumption by probing a fresh position inside the shedding vortex street or shifting the Reynolds-number regime to compare how $\\nu_t / \\nu$ and $\\rho E$ respond.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["reynoldsExp", "yLog"],
      visibleLayers: ["bl_grid", "wake", "nut_hist"],
      focusHandles: ["wake"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Falsify the uniform-viscosity assumption by sampling a new wake location or testing a different Reynolds-number regime.",
        hint: "How does moving across alternating wake eddies or changing Reynolds number alter turbulent mixing intensity $\\nu_t / \\nu$ relative to quiet freestream air?",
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
        "Sampling the shedding wake and varying Reynolds number refutes the single-linear-scale assumption. Conserved total energy rho*E stays smoothly bounded across the passage, whereas Spalart-Allmaras eddy viscosity nu_t spans up to four orders of magnitude from near molecular viscosity in quiet freestream air to hundreds or thousands of times higher inside wake shear cores, climbing further with Re. Training neural CFD surrogates in log space ln(1 + nu_t/nu) balances errors across decades, with the practical caveat that inverting the exponential amplifies relative noise in peak wake cores unless paired with calibrated uncertainty bounds.",
      microCheck: {
        question:
          "A surrogate model is trained with standard unweighted L2 loss on raw Spalart-Allmaras eddy viscosity $\\nu_t$ alongside total energy $\\rho E$. Why do near-wall and quiet-air $\\nu_t$ predictions collapse in accuracy even while $\\rho E$ fits cleanly?",
        options: [
          "Because $\\rho E$ becomes mathematically undefined inside attached boundary layers whenever $y^+ \\le 1$",
          "Because $\\nu_t$ is strictly uniform across every mesh cell, leaving zero variance for gradient descent to learn",
          "Because $\\nu_t$ spans three to four orders of magnitude between quiet air and wake cores, so unweighted L2 loss is dominated by a tiny fraction of peak wake cells unless log-scaled",
          "Because Spalart-Allmaras eddy viscosity switches sign to negative values inside the viscous sublayer"
        ],
        correctIndex: 2,
        hint: "If peak wake $\\nu_t$ is `1,000` times larger than near-wall $\\nu_t$, how much squared error weight do quiet and near-wall cells carry under unweighted L2 loss?",
        explanation:
          "Total energy $\\rho E$ stays within a narrow bounded band, whereas eddy viscosity $\\nu_t$ spikes by $10^2$ to $10^4$ times inside turbulent wakes. Under unweighted L2 loss, errors on a few peak wake cells swamp near-wall cells by factors of $10^6$, which is why log-space scaling $\\ln(1 + \\nu_t/\\nu)$ is required."
      },
      takeaway:
        "Turbulent eddy viscosity spans multiple orders of magnitude between quiet outer air and shedding wake cores, requiring logarithmic scaling to resolve its heavy tail.",
      formalization: {
        label: "Strouhal Shedding & Heavy-Tailed SA νₜ",
        formula:
          "St = \\frac{f D}{U_\\infty} \\approx 0.198\\left(1 - \\frac{19.7}{Re}\\right), \\qquad \\nu_t/\\nu \\in [10^{-6},\\, 10^3]",
        note:
          "Cylinder wakes lock onto $\\mathrm{St} \\approx 0.20$ at high $\\mathrm{Re}$, while heavy-tailed Spalart-Allmaras $\\nu_t$ skew motivates logarithmic transforms and conformal uncertainty intervals.",
        citations: ["pope2000", "jia2026conformal"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab11-q1-mach-cone-angle",
      title: "Mach Cone Scaling From Ma = 2 to Ma = 4",
      question:
        "A supersonic wind tunnel runs at $\\mathrm{Ma} = 2.0$, forming a trailing Mach cone with half-angle $\\mu = 30^\\circ$ via $\\sin\\mu = 1/\\mathrm{Ma}$. If the tunnel accelerates to $\\mathrm{Ma} = 4.0$, how does the cone half-angle $\\mu$ change?",
      options: [
        "It widens to $\\mu = 60^\\circ$ because faster flow pushes acoustic waves farther sideways",
        "It narrows to $\\mu = \\arcsin(1/4) \\approx 14.5^\\circ$, slightly smaller than $15^\\circ$ because $\\sin\\mu$ (not $\\mu$ itself) halves",
        "It stays fixed at $\\mu = 30^\\circ$ because the speed of sound $a$ sets a universal cone angle in ideal gases",
        "It halves linearly to exactly $\\mu = 15.0^\\circ$ because $\\mu$ is strictly inversely proportional to $\\mathrm{Ma}$"
      ],
      correctIndex: 1,
      hint: "In $\\sin\\mu = 1/\\mathrm{Ma}$, halving $\\sin\\mu$ from $0.50$ to $0.25$ gives $\\mu = \\arcsin(0.25)$; is $\\sin 15^\\circ$ equal to $0.25$ or slightly larger?",
      explanation:
        "Because $\\sin\\mu = a / U = 1 / \\mathrm{Ma}$, doubling $\\mathrm{Ma}$ from `2` to `4` halves $\\sin\\mu$ from `0.50` to `0.25`, yielding $\\mu = \\arcsin(0.25) \\approx 14.48^\\circ$. Because $\\sin\\mu$ curves concavely downward on $[0, 90^\\circ]$, halving $\\sin\\mu$ shrinks $\\mu$ slightly past half of $30^\\circ$ ($\\sin 15^\\circ \\approx 0.259 > 0.25$)."
      ,
      presetPatch: { mode: "mach", mach: 2.0, camber: 0.2, yLog: 0.0, reynoldsExp: 6.5 },
      visibleLayers: ["acoustic"],
      hudIndices: [0, 2]
    },
    {
      id: "lab11-q2-normal-shock-jump",
      title: "Stagnation Pressure Across an Adiabatic Normal Shock",
      question:
        "An engineer notes that a standing normal shock inside a choked turbine exit is adiabatic (zero heat transfer, so stagnation temperature stays conserved: $T_{02} = T_{01}$) and concludes that stagnation pressure must also stay conserved ($p_{02} = p_{01}$). What is the flaw in their reasoning?",
      options: [
        "Total enthalpy drops across a standing normal shock, so $T_{02}$ actually falls well below $T_{01}$",
        "Because static pressure jumps ($p_2 > p_1$), stagnation pressure actually increases ($p_{02} > p_{01}$) across the shock",
        "Although the shock is adiabatic, shock compression is thermodynamically irreversible ($\\Delta s > 0$), forcing usable stagnation pressure to drop via $p_{02}/p_{01} = e^{-\\Delta s/R} < 1$ while $\\mathrm{Ma}_2$ drops subsonic",
        "Stagnation pressure drops only because normal shocks violate Rankine-Hugoniot momentum conservation"
      ],
      correctIndex: 2,
      hint: "Does an adiabatic process automatically mean an isentropic ($\\Delta s = 0$) process when viscous and thermal dissipation occur inside a razor-thin shock front?",
      explanation:
        "Adiabatic means zero heat leaves the control volume ($T_{02} = T_{01}$), not zero entropy generation. Steep internal velocity and temperature gradients inside the shock irreversibly generate entropy ($\\Delta s > 0$), which reduces recoverable stagnation pressure strictly as $p_{02}/p_{01} = \\exp(-\\Delta s/R) < 1$ as flow snaps from $\\mathrm{Ma}_1 > 1$ to $\\mathrm{Ma}_2 < 1$."
      ,
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.32, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["acoustic", "shock"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab11-q3-yplus-formula",
      title: "Reynolds Scaling of First-Cell Height and Voxel Cost",
      question:
        "A wing accelerates to a higher Reynolds number so wall shear stress $\\tau_w$ quadruples at fixed density $\\rho$ and kinematic viscosity $\\nu$. To maintain a wall-resolved first cell at $y^+ = 1$, how must physical cell height $\\Delta y_1$ change, and what happens to an isotropic 3D cubic voxel grid?",
      options: [
        "$\\Delta y_1$ must shrink by `4x`, leaving isotropic 3D cell count unchanged because chord $L$ is fixed",
        "$\\Delta y_1$ must double because faster air thickens the viscous sublayer proportionally to $u_\\tau$",
        "$\\Delta y_1$ stays unchanged because dimensionless $y^+ = 1$ automatically adapts inside the solver",
        "Because $u_\\tau = \\sqrt{\\tau_w/\\rho}$ doubles, $\\Delta y_1 = \\nu/u_\\tau$ must halve (`2x` thinner), multiplying an isotropic 3D cubic voxel grid by `8x`"
      ],
      correctIndex: 3,
      hint: "When $\\tau_w$ quadruples, by what factor does $u_\\tau = \\sqrt{\\tau_w / \\rho}$ grow, and what happens to $\\Delta y_1 = \\nu / u_\\tau$ and 3D cubic voxel count $(L / \\Delta y_1)^3$?",
      explanation:
        "Quadrupling wall shear stress $\\tau_w$ doubles friction velocity $u_\\tau = \\sqrt{\\tau_w/\\rho}$. Holding $y^+ = \\Delta y_1 u_\\tau / \\nu = 1$ requires halving physical wall spacing $\\Delta y_1$. In an isotropic 3D cubic voxel grid, halving spacing along all three axes multiplies total cell count by $2^3 = 8\\times$, explaining why CFD relies on anisotropic wall inflation layers."
      ,
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.8 },
      visibleLayers: ["bl_grid"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab11-q4-wall-law",
      title: "Evaluating the Log-Law Inside the Viscous Sublayer",
      question:
        "A CFD developer accidentally evaluates the turbulent log-law formula $u^+ = (1/0.41)\\ln y^+ + 5.2$ directly at a wall-resolved first cell sitting at $y^+ = 1.0$. What fails both mathematically and physically?",
      options: [
        "At $y^+ = 1.0$, $\\ln 1 = 0$ predicts $u^+ = 5.2$ instead of the true linear viscous-sublayer value $u^+ = y^+ = 1.0$, ignoring that the solid wall damps out turbulent eddies so molecular shear governs",
        "The log-law matches the viscous sublayer identically at $y^+ = 1.0$ and only diverges past $y^+ = 300$",
        "At $y^+ = 1.0$, the log-law predicts $u^+ = 0$, which matches the no-slip wall identically",
        "The log-law becomes complex-valued for every $y^+ < 30$ because $\\ln y^+$ is undefined below $30$"
      ],
      correctIndex: 0,
      hint: "Substitute $y^+ = 1.0$ into both $u^+ = y^+$ and $u^+ = (1/0.41)\\ln y^+ + 5.2$: why do turbulent Reynolds stresses vanish right next to a solid wall?",
      explanation:
        "Substituting $y^+ = 1$ into the log-law gives $u^+ = 5.2$ (and diverges to $-\\infty$ as $y^+ \\to 0$), overpredicting velocity by more than `5x`. Inside $y^+ \\le 5$, the impermeable no-slip wall damps turbulent fluctuations so molecular viscosity carries nearly all shear stress, enforcing the linear profile $u^+ = y^+$."
      ,
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["bl_grid"],
      hudIndices: [0, 1]
    },
    {
      id: "lab11-q5-strouhal-wake",
      title: "Strouhal Scaling of Bluff-Body Vortex Shedding",
      question:
        "Wind blows at $U_\\infty = 20\\text{ m/s}$ past a cylindrical strut of diameter $D = 0.10\\text{ m}$ with Strouhal number $\\mathrm{St} = f D / U_\\infty \\approx 0.20$. If wind speed doubles to $40\\text{ m/s}$ while the engineer swaps in a thinner strut of diameter $D = 0.05\\text{ m}$, how does shedding frequency $f$ change?",
      options: [
        "It stays fixed at $f = 40\\text{ Hz}$ because doubling $U_\\infty$ and halving $D$ cancel out",
        "It doubles from $40\\text{ Hz}$ to $80\\text{ Hz}$ because only freestream speed shifts vortex pitch",
        "It quadruples from $40\\text{ Hz}$ to $160\\text{ Hz}$, because $f = \\mathrm{St}\\cdot U_\\infty / D$ scales linearly with $U_\\infty$ and inversely with $D$",
        "It drops by a factor of four from $40\\text{ Hz}$ to $10\\text{ Hz}$ because thinner cylinders shed slower wakes"
      ],
      correctIndex: 2,
      hint: "Solve $\\mathrm{St} = f D / U_\\infty$ for $f$: when $U_\\infty$ multiplies by `2` in the numerator and $D$ divides by `2` in the denominator, what is the net multiplier?",
      explanation:
        "Baseline frequency is $f_1 = (0.20 \\times 20) / 0.10 = 40\\text{ Hz}$. Doubling $U_\\infty$ to `40` m/s and halving $D$ to `0.05` m yields $f_2 = (0.20 \\times 40) / 0.05 = 160\\text{ Hz}$ ($4\\times$ higher), explaining why thin cables reach audible singing frequencies in high winds and why structural resonance checks must track both speed and thickness."
      ,
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["wake", "nut_hist"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-turbine-blade",
      slideIds: ["intro-0-overview", "intro-1-turbine-blade"],
      title: "Quasi-1D Continuity, Low-Mach Stiffness, and Cascade Acceleration",
      category: "theory",
      formula:
        "\\dot{m} = \\rho(x)\\, U(x)\\, A(x) = \\text{const}, \\qquad \\frac{d\\rho}{\\rho} + \\frac{dU}{U} + \\frac{dA}{A} = 0",
      markdown:
        "In a steady turbine blade passage with cross-sectional area $A(x)$, mass conservation fixes $\\dot{m} = \\rho U A$ across every axial station [@anderson2010]. Taking logarithmic differentials splits geometric pinching into a density change $d\\rho/\\rho$ and a velocity change $dU/U$. For $\\mathrm{Ma} < 0.3$, density variations scale as $O(\\mathrm{Ma}^2)$ so incompressible approximations hold within `5%`; however, running an unpreconditioned compressible solver in that low-Mach limit suffers severe acoustic stiffness because eigenvalue condition number $(U + a)/U = 1 + 1/\\mathrm{Ma}$ diverges as $\\mathrm{Ma} \\to 0$ [@dixon2014turbo; @ferziger2020].",
      citations: ["anderson2010", "dixon2014turbo", "ferziger2020"]
    },
    {
      id: "dd-intro-2-mach-sound",
      slideId: "intro-2-mach-sound",
      title: "Thermodynamic Sound Speed, Characteristics, and Boundary Conditions",
      category: "theory",
      formula:
        "a = \\sqrt{\\left(\\frac{\\partial p}{\\partial \\rho}\\right)_s} = \\sqrt{\\gamma R T}, \\qquad \\lambda_\\pm = u \\pm a",
      markdown:
        "Linearizing the 1D isentropic Euler equations yields three characteristic wave speeds: the entropy/contact wave $u$ and two acoustic waves $u \\pm a$, where $a = \\sqrt{\\gamma R T}$ with $\\gamma = 1.4$ and $R = 287\\text{ J/(kg}\\cdot\\text{K)}$ for air [@anderson2010]. Whenever $u < a$ ($\\mathrm{Ma} < 1$), $u - a < 0$ carries information upstream against the flow. Well-posedness therefore dictates specifying two inflow quantities (e.g., stagnation $p_0, T_0$) and one outflow condition (static back-pressure $p_{\\text{exit}}$); over-specifying all variables at a subsonic inlet reflects spurious acoustic waves back into the passage [@leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-intro-3-mach-cone",
      slideId: "intro-3-mach-cone",
      title: "Conservative Flux Form, Weak Solutions, and the Lax-Wendroff Theorem",
      category: "theory",
      formula:
        "\\frac{\\partial}{\\partial t}\\begin{bmatrix}\\rho\\\\\\rho\\mathbf{u}\\\\\\rho E\\end{bmatrix} + \\nabla\\cdot\\begin{bmatrix}\\rho\\mathbf{u}\\\\\\rho\\mathbf{u}\\otimes\\mathbf{u}+p\\mathbf{I}-\\boldsymbol{\\tau}\\\\(\\rho E+p)\\mathbf{u}-\\boldsymbol{\\tau}\\cdot\\mathbf{u}+\\mathbf{q}\\end{bmatrix} = 0",
      markdown:
        "When $\\mathrm{Ma} > 1$, all three characteristics $u, u \\pm a$ point downstream inside the Mach cone $\\sin\\mu = 1/\\mathrm{Ma}$, turning steady Euler flow purely hyperbolic so every supersonic inflow variable must be specified and zero conditions imposed at supersonic exits [@anderson2010]. Crucially, discretizing primitive variables $(p, u, T)$ instead of conservative state $U = [\\rho, \\rho\\mathbf{u}, \\rho E]^\\top$ breaks telescoping flux cancellation across shocks; by the Lax-Wendroff theorem, only consistent conservative finite-volume schemes converge to weak solutions with physically correct shock speeds [@leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-intro-4-throat-shock",
      slideId: "intro-4-throat-shock",
      title: "Choked Mass Flow and Cubic Weak-Shock Entropy Scaling",
      category: "theory",
      formula:
        "\\frac{p_{02}}{p_{01}} = \\exp\\!\\left(-\\frac{\\Delta s}{R}\\right) < 1, \\qquad \\frac{\\Delta s}{R} \\approx \\frac{2\\gamma}{3(\\gamma+1)^2}(\\mathrm{Ma}_1^2 - 1)^3",
      markdown:
        "In a converging-diverging VKI-LS59 cascade, sonic choking fixes the critical throat area $A^*$ where $\\mathrm{Ma} = 1$, locking maximum mass flux regardless of downstream pressure drops [@dixon2014turbo]. Across the standing normal shock in the diverging exit, the second law enforces $\\Delta s = s_2 - s_1 > 0$ for $\\mathrm{Ma}_1 > 1$ (ruling out unphysical expansion shocks). Taylor-expanding Rankine-Hugoniot shows weak-shock entropy loss grows cubically as $(\\mathrm{Ma}_1^2 - 1)^3$, explaining why transonic airfoils tolerate $\\mathrm{Ma}_1 \\approx 1.15$ shocks cleanly while $\\mathrm{Ma}_1 > 1.3$ shocks trigger severe total-pressure loss and wave drag [@anderson2010].",
      citations: ["anderson2010", "dixon2014turbo"]
    },
    {
      id: "dd-intro-5-yplus-wall",
      slideId: "intro-5-yplus-wall",
      title: "Inner Viscous Length Scale and Reynolds Aspect-Ratio Scaling",
      category: "theory",
      formula:
        "\\delta_\\nu = \\frac{\\nu}{u_\\tau}, \\qquad u_\\tau = \\sqrt{\\frac{\\tau_w}{\\rho}}, \\qquad C_f \\approx 0.058\\,\\mathrm{Re}_x^{-1/5}",
      markdown:
        "Near a no-slip surface, the inner viscous length $\\delta_\\nu = \\nu / u_\\tau$ scales as $L\\,\\mathrm{Re}^{-1} C_f^{-1/2} \\sim L\\,\\mathrm{Re}^{-0.9}$ for turbulent boundary layers [@pope2000]. At $\\mathrm{Re} = 2 \\times 10^6$ on a `0.1` m turbine chord, $\\delta_\\nu$ collapses to `~1` micrometer while the outer chord spans `100,000` wall units. Resolving $y^+ = y / \\delta_\\nu \\le 1$ therefore forces cell aspect ratios of `100:1` to `800:1` in wall-normal inflation prisms, creating stiff diagonally-skewed Jacobians that require line-implicit smoothers or multigrid preconditioning in production CFD solvers [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-intro-6-wake-vortex",
      slideId: "intro-6-wake-vortex",
      title: "Hopf Bifurcation, Drag Crisis, and Roshko's Strouhal Law",
      category: "theory",
      formula:
        "\\mathrm{St}(\\mathrm{Re}) = \\frac{f D}{U_\\infty} \\approx 0.198\\left(1 - \\frac{19.7}{\\mathrm{Re}}\\right) \\quad (\\mathrm{Re} \\gtrsim 100)",
      markdown:
        "Above the critical supercritical Hopf bifurcation near $\\mathrm{Re} \\approx 47$, the symmetric recirculation bubble behind a circular cylinder loses linear stability to an absolute wake instability, locking into periodic Von Karman shedding [@pope2000]. While $\\mathrm{St} \\approx 0.20$ stays nearly flat across subcritical $300 < \\mathrm{Re} < 2 \\times 10^5$, reaching the critical drag-crisis regime ($\\mathrm{Re} \\approx 3 \\times 10^5$) trips the cylinder boundary layer turbulent, narrows the wake, drops drag by `~3x`, and jumps $\\mathrm{St}$ past `0.35`. Steady RANS averages out shedding completely, underpredicting unsteady side loads and base drag [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-step-1-conservative-state",
      slideId: "conservative-state",
      title: "Upwind Characteristic Splitting and Equation of State Closure",
      category: "systems",
      formula:
        "p = (\\gamma - 1)\\left(\\rho E - \\frac{1}{2}\\rho(u^2 + v^2)\\right), \\qquad \\mathbf{F}_{i+1/2} = \\mathbf{F}^{\\text{Roe}}(U_L, U_R)",
      markdown:
        "Because acoustic eigenvalues $u \\pm a$ reverse sign across $\\mathrm{Ma} = 1$, centered finite differences excite grid-scale Gibbs oscillations across shocks. Godunov and Roe Riemann solvers split interface fluxes by eigenvalue sign so supersonic signals propagate strictly from upstream to downstream, paired with entropy fixes near sonic points where $|u - a| \\to 0$ [@leveque2002]. Recovering pressure $p$ from conservative $U = [\\rho, \\rho u, \\rho v, \\rho E]$ subtracts kinetic energy $\\frac{1}{2}\\rho|\\mathbf{u}|^2$ from total energy $\\rho E$; in hypersonic flow where kinetic energy dwarfs internal energy, floating-point cancellation can produce negative pressure unless dual-energy or positivity-preserving limiters guard the update [@anderson2010].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-step-2-mach-shocks",
      slideId: "mach-shocks",
      title: "Area-Mach Derivation and Rankine-Hugoniot Jump Closure",
      category: "theory",
      formula:
        "(\\mathrm{Ma}^2 - 1)\\frac{dU}{U} = \\frac{dA}{A}, \\qquad \\frac{p_2}{p_1} = 1 + \\frac{2\\gamma}{\\gamma+1}(\\mathrm{Ma}_1^2 - 1)",
      markdown:
        "Combining steady continuity ($d\\rho/\\rho + dU/U + dA/A = 0$), Euler momentum ($dp = -\\rho U\\,dU$), and isentropic sound speed ($dp/d\\rho = a^2$) eliminates $d\\rho$ directly to give $(\\mathrm{Ma}^2 - 1)\\,dU/U = dA/A$ [@anderson2010]. For $\\mathrm{Ma} > 1$, density rises so rapidly under compression that narrowing area ($dA < 0$) forces velocity to drop ($dU < 0$). Across a standing normal shock, integrating the weak-form conservation laws $[\\rho u] = 0$, $[\\rho u^2 + p] = 0$, and $[h + u^2/2] = 0$ yields the exact Rankine-Hugoniot jump without assuming differentiability, and guarantees post-shock flow always snaps subsonic ($\\mathrm{Ma}_2 < 1$) with a finite density ceiling $(\\gamma+1)/(\\gamma-1) = 6$ for diatomic air as $\\mathrm{Ma}_1 \\to \\infty$ [@leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-bridge-3a-wall-units",
      slideId: "bridge-3a-wall-units",
      title: "Prandtl's Mixing-Length Derivation and Equilibrium Breakdown",
      category: "theory",
      formula:
        "\\tau_w = \\mu\\frac{du}{dy} - \\rho\\overline{u'v'}, \\qquad \\frac{du^+}{dy^+} = \\frac{1}{\\kappa y^+} \\implies u^+ = \\frac{1}{\\kappa}\\ln y^+ + B",
      markdown:
        "Inside the constant-stress inner layer, total shear $\\tau_w$ splits into molecular viscosity $\\mu\\,du/dy$ and turbulent Reynolds stress $-\\rho\\overline{u'v'}$ [@pope2000]. For $y^+ \\le 5$, impermeability damps normal fluctuations as $v' \\sim y^2$ so Reynolds stress vanishes as $O(y^3)$, leaving $\\mu\\,du/dy = \\tau_w$ and $u^+ = y^+$. In the overlap layer ($30 \\le y^+ \\lesssim 0.2\\delta^+$), Prandtl's mixing length $\\ell_m = \\kappa y$ gives $du^+/dy^+ = 1/(\\kappa y^+)$, integrating to the log-law ($\\kappa \\approx 0.41, B \\approx 5.2$). Under strong adverse pressure gradients or near separation ($\\tau_w \\to 0$), the constant-stress assumption fails and $u_\\tau \\to 0$ makes standard $y^+$ scaling singular [@pope2000].",
      citations: ["pope2000"]
    },
    {
      id: "dd-bridge-3b-canvas-vs-inspector",
      slideId: "bridge-3b-canvas-vs-inspector",
      title: "Inflation Prism Layers and Implicit CFL Stiffness in Production CFD",
      category: "systems",
      formula:
        "\\Delta y_k = \\Delta y_1 \\cdot r^{k-1} \\quad (r \\in [1.10, 1.25]), \\qquad \\Delta t_{\\text{exp}} \\le \\mathrm{CFL}\\frac{\\Delta y_1}{|u| + a}",
      markdown:
        "Industrial finite-volume meshes wrap curved CAD surfaces in `25` to `45` geometrically expanding prism layers with growth ratio $r \\approx 1.15$ to `1.20` before transitioning to outer tetrahedra [@ferziger2020]. Keeping first-cell $y^+ \\le 1$ captures wall shear without exploding far-field cell counts, yet imposes a crippling explicit acoustic CFL restriction: at $\\Delta y_1 = 1\\,\\mu\\text{m}$ and $a = 340\\text{ m/s}$, explicit time steps shrink below `3` nanoseconds. Practical compressible solvers therefore rely on implicit backward-Euler or dual-time-stepping schemes with line-implicit sweeps normal to the wall [@ferziger2020].",
      citations: ["ferziger2020"]
    },
    {
      id: "dd-step-3-yplus-boundary",
      slideId: "yplus-boundary",
      title: "Why Uniform Voxels Scale as Re^2.7 and Wall-Function Tradeoffs",
      category: "systems",
      formula:
        "N_{\\text{iso,3D}} \\propto \\left(\\frac{L}{\\Delta y_1}\\right)^3 \\sim \\mathrm{Re}^{2.7} \\gg N_{\\text{stretched}}",
      markdown:
        "Resolving $y^+ = 1$ with isotropic cubic voxels everywhere scales 3D cell count roughly as $\\mathrm{Re}^{2.7}$, turning a single wing at $\\mathrm{Re} = 10^7$ into trillions of cells [@pope2000]. Placing a coarse cell center past $y^+ = 300$ avoids that memory wall only by skipping the entire inner layer, corrupting drag and stall onset unless coupled to an equilibrium wall function (valid in $30 \\le y^+ \\le 300$ on attached flow, but unreliable in separated wakes or buffer-layer $5 < y^+ < 30$ dead zones). This exact multiscale geometric stiffness motivates the stretched-mesh neural operators examined in Lab `1.2` [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-bridge-4a-rans-nut",
      slideId: "bridge-4a-rans-nut",
      title: "Boussinesq Hypothesis, Spalart-Allmaras Damping, and Strain-Rate Failure",
      category: "theory",
      formula:
        "-\\overline{u'_i u'_j} = 2\\nu_t S_{ij} - \\frac{2}{3}k\\,\\delta_{ij}, \\qquad \\nu_t = \\tilde{\\nu}\\,f_{v1}(\\chi), \\quad \\chi = \\frac{\\tilde{\\nu}}{\\nu}",
      markdown:
        "Linear RANS closures invoke the Boussinesq hypothesis, aligning Reynolds stresses with mean strain rate $S_{ij}$ through a scalar eddy viscosity $\\nu_t$ [@pope2000]. The one-equation Spalart-Allmaras transport model evolves working variable $\\tilde{\\nu}$ (which behaves linearly in the log layer, aiding numerical accuracy on stretched prisms) and applies near-wall damping $f_{v1} = \\chi^3 / (\\chi^3 + c_{v1}^3)$ ($c_{v1} = 7.1$) so $\\nu_t$ vanishes as $(y^+)^3$ in the viscous sublayer while climbing to $10^2$ to $10^3\\nu$ inside wakes. Because scalar $\\nu_t$ assumes isotropic stress-strain alignment, SA struggles with strong streamline curvature, swirl, and massively separated wakes [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-step-4-karman-nut",
      slideId: "karman-nut",
      title: "Heavy-Tailed Eddy Viscosity Skew and Conformal Calibration",
      category: "systems",
      formula:
        "\\hat{y}_{\\log} = \\ln\\!\\left(1 + \\frac{\\nu_t}{\\nu}\\right), \\qquad \\mathbb{P}\\!\\left(\\nu_t \\in \\hat{C}(x)\\right) \\ge 1 - \\alpha",
      markdown:
        "Because Spalart-Allmaras eddy viscosity spans four orders of magnitude between laminar freestream regions and shedding vortex cores, unweighted L2 regression losses on raw $\\nu_t$ are dominated by a tiny fraction of peak wake cells while ignoring near-wall accuracy [@jia2026conformal]. Modern 3D neural CFD pipelines train in log-transformed targets $\\ln(1 + \\nu_t/\\nu)$ to equalize gradient contributions across decades, yet inverting $\\exp(\\hat{y}_{\\log}) - 1$ turns additive log-space error into multiplicative physical error in the wake tail. Pairing log-space training with distribution-free conformal prediction bands delivers finite-sample coverage guarantees where wake uncertainty peaks [@jia2026conformal; @pope2000].",
      citations: ["jia2026conformal", "pope2000"]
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
