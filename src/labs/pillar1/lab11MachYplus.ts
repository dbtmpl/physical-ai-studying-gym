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
      body: "Imagine standing beside a jet engine while hot exhaust gas squeezes between curved metal turbine blades at hundreds of meters per second. On screen right now, you are looking at a 2D slice of one curved blade passage, where light-blue streamlines and moving tracer dots flow from left to right between the solid gray upper and lower walls. Notice how the curved blades pinch the middle of the channel into a narrow throat before opening up again toward the right exit.\n\nWhy does this simple curved passage create some of the hardest puzzles in aerospace engineering? Before shaping a single turbine blade, engineers must answer three physical questions. First, can pressure signals swim upstream to warn approaching air that a narrow throat lies ahead? Second, where do abrupt shock waves form and jump static pressure across a razor-thin front? Third, how thin must simulation cells be right against the metal surface to capture wall friction drag accurately? Over the next five slides, we unpack each physical regime one visual layer at a time.",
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
      body: "Slide 1 showed air squeezing through the curved turbine passage, so now let us ask how approaching gas knows that a narrow throat lies ahead. Any tiny pressure bump in air launches an expanding circular sound ripple moving outward at the **speed of sound** $a$, which is roughly `340` meters per second in sea-level air. To compare how fast the flow moves against how fast pressure warnings spread, aerodynamicists define the **Mach number** $\\mathrm{Ma} = U / a$, where $U$ is the local air speed.\n\nLook at the pulsing blue circles expanding around the probe on screen right now. Because the incoming air is **subsonic** ($\\mathrm{Ma} < 1$), every sound ripple outruns the moving flow and travels both forward and backward. Physicists call this two-way communication **elliptic** coupling because a downstream wall bump can warn upstream air ahead of time, letting streamlines bend smoothly before reaching the throat. Why is this interesting? Once air moves faster than sound on the next slide, that upstream warning disappears completely.",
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
      body: "Slide 2 showed subsonic sound rings swimming upstream to warn incoming air. Now watch what happens past the speed of sound in **supersonic** flow ($\\mathrm{Ma} > 1$). Sound ripples still expand at speed $a$, but the fast stream sweeps every circle downstream faster than it can grow backward. Those overlapping waves pile along a sharp orange V-shaped **Mach cone**, whose half-angle $\\mu$ obeys $\\sin\\mu = 1 / \\mathrm{Ma}$. Upstream air gets zero warning until it crosses the cone, flipping the physics from two-way elliptic reach to one-way **hyperbolic** propagation.\n\nWhy does this shift matter? Supersonic air cannot adjust gradually, so pressure and density can jump abruptly across shocks. To track sharp jumps without losing mass or energy, compressible solvers evolve the top-left **conservative state vector** $U = [\\rho, \\rho u, \\rho v, \\rho E]$: mass density $\\rho$, momentum per volume ($\\rho u$, $\\rho v$), and total energy per volume $\\rho E$. Next, we see how pinching the throat triggers a standing shock.",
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
      body: "Slide 3 showed supersonic air sweeping sound waves downstream, and now we combine subsonic inflow with a pinched blade passage. This geometry mirrors the **VKI-LS59** turbine cascade, a classic von Karman Institute test blade. As subsonic air squeezes into the narrowest **throat**, it accelerates until hitting $\\mathrm{Ma} = 1$. The passage is then **choked**, carrying peak possible mass flow because no downstream pressure dip can signal back past the sonic throat.\n\nPast the throat, the widening exit pushes air above $\\mathrm{Ma} = 1$ until it snaps abruptly back to subsonic speed across the orange **normal shock**. This shock is a real physical jump obeying **Rankine-Hugoniot** conservation of mass, momentum, and energy from upstream state $1$ to downstream state $2$. Static pressure leaps ($p_2 / p_1 > 1$), yet unlike reversible **isentropic** flow, real shock compression raises entropy and wastes usable **stagnation pressure** ($p_{02} < p_{01}$). Next, we zoom onto the metal wall where friction rules.",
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
      body: "Slides 1 through 4 followed fast air in the open channel. Now zoom microscopically onto the solid metal blade surface at the bottom of the screen. In real fluids, friction pins air touching a solid wall to exact zero speed (the **no-slip condition**, $u = 0$). Within microns above the hatched wall, air accelerates steeply along the blue **velocity profile** $u(y)$, forming a razor-thin **boundary layer**.\n\nThe dimensionless **Reynolds number** $\\mathrm{Re} = U L / \\nu$ divides fluid inertia (speed $U$ times blade length $L$) by kinematic viscosity $\\nu$. At flight Reynolds numbers above one million, wall shear stress $\\tau_w$ crushes this layer to micrometers. Engineers measure height in dimensionless **wall units** $y^+ = y u_\\tau / \\nu$, using **friction velocity** $u_\\tau = \\sqrt{\\tau_w / \\rho}$. Resolving $y^+ \\le 1$ requires green cells stretched `25` to `800` times wider than tall; coarse cubic cells are a discretization artifact that vaults over the layer and ruins drag. Next, we watch boundary layers peel off behind a blunt cylinder.",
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
      body: "Slide 5 zoomed into an attached boundary layer hugging a wall. Now look at the lower panel showing air streaming past a solid round cylinder or thick blade trailing edge. Because the obstacle curves away steeply, slow near-wall boundary layers cannot stay glued to the rear face. Instead, they peel off alternately from top and bottom and roll into a rhythmic row of spinning orange and blue eddies called a **Von Karman vortex street**.\n\nWhy do engineers track this wake carefully? Each shedding eddy pushes sideways on the body, making cables hum, chimneys sway, and turbine blades vibrate under fatigue loads. Across a wide range of speeds and diameters $D$, shedding frequency $f$ locks onto a nearly constant dimensionless **Strouhal number** $\\mathrm{St} = f D / U_\\infty \\approx 0.20$. Unlike a mesh artifact, this unsteady wake is genuine fluid physics every CFD solver must respect. Next, you take the controls to test shocks, wall meshes, and wakes directly.",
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
      body: "In Slides 2 and 3, you saw how the speed of sound $a$ (about `340` m/s in sea-level air) divides moving gas into two totally different communication regimes. Right now the passage starts in gentle subsonic flow, so blue acoustic rings expand faster than the stream and warn upstream air ahead of the probe. Notice also the top-left readout displaying the conservative state vector $U = [\\rho, \\rho u, \\rho v, \\rho E]$, which tracks mass density, momentum, and total energy per unit volume at the probe location.\n\nWhy does crossing $\\mathrm{Ma} = 1$ matter so deeply for both physics and numerical solvers? Below Mach `1`, downstream disturbances reach upstream everywhere; firmly above Mach `1`, sound ripples sweep strictly downstream inside a sharp trailing orange Mach cone with half-angle $\\sin\\mu = 1 / \\mathrm{Ma}$. Drag the **Mach Probe** along the channel to watch local Mach number and $U$ respond, and accelerate the inflow firmly into the supersonic regime until upstream acoustic warning vanishes completely.",
      tryPrompt:
        "Accelerate the incoming air firmly into the supersonic regime so blue upstream rings fold into a sharp orange trailing Mach cone, and drag the Mach Probe along the passage.",
      presetPatch: { mode: "mach", mach: 0.55, camber: 0.18, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["mach"],
      visibleLayers: ["passage", "acoustic", "state_vec"],
      focusHandles: ["emitter"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.15, nx: 0.56, ny: 0.50 },
      goal: {
        prompt: "Drive the passage inflow firmly into the supersonic regime so upstream acoustic waves disappear into a trailing Mach cone.",
        hint: "Increase the Inflow Mach control well past the sonic boundary (Ma = 1) until the blue circles collapse cleanly behind the orange cone boundary.",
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
        "You just triggered the fundamental elliptic-to-hyperbolic transition of compressible gas dynamics. While air stays slower than sound, pressure ripples propagate in all directions and smooth out oncoming flow ahead of obstacles. Once inflow speed climbs well past sound speed, acoustic waves cannot travel upstream at all and instead pile along the Mach cone boundary, forcing numerical CFD schemes to use directional upwind fluxes rather than centered stencils.",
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
      body: "Step 1 showed that crossing $\\mathrm{Ma} = 1$ traps acoustic warnings strictly downstream. That same sonic boundary flips another everyday intuition upside down: squeezing a garden hose speeds up slow water, yet squeezing a supersonic jet actually slows it down. The quasi-1D **Area-Mach relation**, $(\\mathrm{Ma}^2 - 1)\\,dU / U = dA / A$ (where $dA$ is the tiny change in channel area $A$), reverses sign right at $\\mathrm{Ma} = 1$ because gas density drops faster than area shrinks once flow turns supersonic.\n\nOn screen, subsonic air enters the curved VKI-LS59 passage and accelerates toward the throat. Narrowing the blade throat drives the minimum area to exact sonic choking ($\\mathrm{Ma} = 1$), letting the widening exit accelerate air into supersonic speed before it slams back to subsonic across a stationary orange **normal shock**. Pinch the passage until that shock more than doubles static pressure across the jump, and then explore how raising inflow speed into the supersonic range makes the narrowing throat decelerate the jet instead.",
      tryPrompt:
        "Pinch the curved turbine passage until the choked throat creates a strong standing normal shock that more than doubles static pressure across the jump.",
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.24, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["mach", "camber"],
      visibleLayers: ["passage", "acoustic", "shock", "state_vec"],
      focusHandles: ["camber", "emitter"],
      hudIndices: [0, 1, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.16, nx: 0.55, ny: 0.50 },
      goal: {
        prompt: "Choke the turbine throat and strengthen the standing normal shock until static pressure more than doubles across the jump.",
        hint: "Drag the Throat Camber handle downward toward the center of the channel (or increase Blade Throat Camber) to narrow the throat and strengthen the diverging supersonic expansion.",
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
        "You just demonstrated choked transonic nozzle physics and irreversible Rankine-Hugoniot shock compression. Narrowing the passage pushed the throat to Mach 1, unlocking supersonic acceleration in the widening exit until downstream back-pressure forced an abrupt normal shock that more than doubled static pressure while sacrificing stagnation pressure. Because real shocks are steep discontinuities, finite-volume solvers must balance conservative fluxes rather than smooth derivatives.",
      microCheck: {
        question:
          "Supersonic air ($\\mathrm{Ma} = 2.0$) enters a converging nozzle throat whose cross-sectional area $A$ narrows smoothly. What happens to the air speed before it reaches the minimum area?",
        options: [
          "It decelerates toward $\\mathrm{Ma} = 1$ as the converging walls compress the supersonic gas",
          "It accelerates even faster, obeying the same garden-hose rule as slow incompressible water",
          "Its velocity stays strictly constant because density and area always cancel identically",
          "It halts immediately to zero speed at the inlet lip before entering the throat"
        ],
        correctIndex: 0,
        hint: "Check the sign of $(\\mathrm{Ma}^2 - 1)$ in the Area-Mach relation when $\\mathrm{Ma} > 1$ and area shrinks ($dA < 0$).",
        explanation:
          "From Area-Mach conservation, $dU / U = (dA / A) / (\\mathrm{Ma}^2 - 1)$. Above Mach 1, the denominator is positive while $dA$ is negative in a converging passage, forcing $dU < 0$ so supersonic flow decelerates toward Mach 1."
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
          body: "Steps 1 and 2 tracked fast compressible flow through the middle of the turbine passage, where wall friction barely acts. Now we switch views onto the solid metal wall, where air locks to zero speed ($u = 0$) and climbs steeply across a hair-thin layer.\n\nTo describe that thin zone universally, fluid physicists build **wall units** from wall shear stress $\\tau_w$, density $\\rho$, and kinematic viscosity $\\nu$. First comes **friction velocity** $u_\\tau = \\sqrt{\\tau_w / \\rho}$, giving dimensionless wall distance $y^+ = y u_\\tau / \\nu$ and scaled speed $u^+ = u / u_\\tau$. Remarkably, every smooth turbulent wall collapses onto one **Law of the Wall**: a linear **viscous sublayer** ($u^+ = y^+$ for $y^+ \\le 5$), a transitional **buffer layer** ($5 < y^+ < 30$), and a **log-law region** ($u^+ = (1/\\kappa)\\ln y^+ + B$ with $\\kappa = 0.41$ and $B = 5.2$ for $y^+ \\ge 30$).",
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
          title: "Reading the Canvas Grid and u(y) Arrows vs. the u+ Inspector",
          body: "Before you drag the near-wall mesh handle on the next slide, let us connect what you see on the main canvas to the wall-unit theory from the previous bridge. Along the bottom of the canvas sits the hatched solid blade wall. Stacked above it are computational grid cells whose vertical thickness starts with the **first cell height** $\\Delta y_1$, while the blue horizontal arrows on the right trace the physical velocity profile $u(y)$ rising smoothly from zero at the surface.\n\nWhy does cell shape matter so dramatically here? Real wall friction lives inside the micron-thin layer near $y^+ \\le 1$. To sample that steep slope without creating billions of tiny cubes everywhere in the sky, CFD meshes use **anisotropic** green cells stretched `25` to `800` times wider along the flow than tall normal to the wall. If a uniform cubic voxel grid tries to skip that stretching, the first cell vaults completely over the viscous and log-law layers, creating a severe numerical discretization artifact. In Sandbox mode, the Inspector also plots the semilog Law of the Wall curve $u^+(\\log_{10} y^+)$ so you can track your first cell across every region.",
          callout: "On screen, compare the stacked cell height directly against the steep blue u(y) velocity arrows rising from the hatched metal wall.",
          presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid"],
          focusHandles: [],
          hudIndices: [0, 1, 3],
          autoPlay: false,
          camera: { scale: 1.08, nx: 0.50, ny: 0.54 }
        }
      ],
      body: "Right now the near-wall mesh starts in the ideal **wall-resolved** regime, with micron-thin green stretched cells tucked inside $y^+ \\le 1$ so the solver directly samples the steep blue $u(y)$ velocity slope at the hatched metal surface. This extreme near-wall stretching is why real aerospace CFD meshes carry huge cell counts and why uniform Cartesian grids struggle on wings and turbine blades.\n\nLet us see what breaks when a grid refuses to pay that stretching tax. Coarsen the first wall cell (or increase the Reynolds number to compress the physical boundary layer even thinner) until the first cell steps completely past the linear sublayer, the buffer layer, and the entire log-law zone. Watch the regime badge shift from green to blue, amber, and finally red **Uniform Grid Failure**, exposing the numerical artifact that destroys skin-friction drag predictions on coarse isotropic voxels.",
      tryPrompt:
        "Coarsen the near-wall mesh (or compress the boundary layer with higher Reynolds number) until the first cell vaults past the entire log-law layer into red uniform-grid failure.",
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["yLog", "reynoldsExp"],
      visibleLayers: ["bl_grid"],
      focusHandles: ["dy1"],
      hudIndices: [0, 1, 3],
      usesClock: false,
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.50, ny: 0.55 },
      goal: {
        prompt: "Push the first wall cell completely beyond the log-law boundary layer so the mesh enters the red uniform-grid failure regime.",
        hint: "Drag the first-cell height handle upward away from the hatched wall (or raise the Reynolds number to thin the boundary layer) until the wall-unit readout crosses past the log-law ceiling.",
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
        "You just exposed the exact discretization failure behind uniform voxel grids at flight Reynolds numbers. Once the first cell center rises above y+ = 300, it sits in the outer stream above both the viscous sublayer and the logarithmic overlap layer, leaving the solver blind to wall shear stress and early stall onset. Industrial CFD avoids this failure either by paying the 25x to 800x stretched-mesh cost to reach y+ <= 1 or by pairing a coarser wall cell with an explicit log-law wall function.",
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
          body: "Step 3 focused on smooth attached wall flow, yet flow behind blunt cylinders breaks into chaotic eddies too costly to resolve directly. Industrial **RANS** (Reynolds-Averaged Navier-Stokes) solvers such as **Spalart-Allmaras (SA)** average out fast fluctuations and model their extra momentum mixing with an effective **eddy viscosity** $\\nu_t$, measured in $\\text{m}^2/\\text{s}$ or as the ratio $\\nu_t / \\nu$.\n\nLook at the bottom-right histogram using **logarithmic bins** where each bucket multiplies by ten from `10^-6` to `10^-2` square meters per second. Smooth total energy $\\rho E$ (blue) clusters tightly, whereas eddy viscosity $\\nu_t$ (orange) sits near zero in quiet air yet spikes hundreds to thousands of times higher inside wakes. On a linear chart, almost every quiet cell would collapse against zero, hiding that four-decade **heavy-tailed** spread.",
          callout: "Logarithmic bins reveal the four-decade heavy tail of eddy viscosity νt alongside smooth, tightly clustered total energy ρE.",
          presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
          visibleLayers: ["bl_grid", "wake", "nut_hist"],
          focusHandles: [],
          hudIndices: [0, 2, 3],
          autoPlay: true,
          camera: { scale: 1.0, nx: 0.50, ny: 0.50 }
        }
      ],
      body: "Now put the wall mesh, the shedding vortex wake, and the eddy-viscosity histogram together in one view. On the bottom left, alternating orange and blue eddies peel off the cylinder in a real **Von Karman vortex street**, oscillating near the classic Strouhal frequency $\\mathrm{St} = f D / U_\\infty \\approx 0.20$. On the bottom right, compare the well-behaved blue distribution of total energy $\\rho E$ against the heavily skewed orange distribution of Spalart-Allmaras eddy viscosity $\\nu_t$.\n\nWhy does this contrast matter for both classical CFD and future neural surrogates in Lab `1.2`? A single global error scale works nicely for bounded fields like $\\rho E$, yet fails badly on heavy-tailed $\\nu_t$ that jumps by orders of magnitude between quiet outer air and narrow wake cores. Sweep the **Wake Probe** through the shedding vortex street, or shift the flow Reynolds number, to see how peak $\\nu_t / \\nu$ and wake structure respond.",
      tryPrompt:
        "Sweep the Wake Probe through different cores of the shedding vortex street, or vary the Reynolds number to observe how heavy-tailed eddy viscosity shifts across logarithmic decades.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleControls: ["reynoldsExp", "yLog"],
      visibleLayers: ["bl_grid", "wake", "nut_hist"],
      focusHandles: ["wake"],
      hudIndices: [0, 2, 3],
      usesClock: true,
      autoPlay: true,
      camera: { scale: 1.0, nx: 0.50, ny: 0.50 },
      goal: {
        prompt: "Sample a fresh position inside the shedding vortex wake with the Wake Probe, or vary the Reynolds number to see peak eddy viscosity shift.",
        hint: "Drag the Wake Probe handle across the alternating blue and orange eddies behind the cylinder, or move the Reynolds Number slider to watch the peak νt/ν ratio respond.",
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
        "Sampling the shedding wake and varying Reynolds number reveals why turbulence closure fields behave so differently from conserved thermodynamic fields. Total energy stays smooth across the entire passage, whereas eddy viscosity spans four orders of magnitude from near molecular viscosity in quiet freestream air to hundreds or thousands of times higher inside wake shear layers. Inspecting νt in log space is therefore essential for debugging RANS solvers and calibrating uncertainty on learned CFD models.",
      microCheck: {
        question:
          "An engineer plots both total energy $\\rho E$ and Spalart-Allmaras eddy viscosity $\\nu_t$ across a turbine wake. Why does $\\nu_t$ require logarithmic bins while $\\rho E$ reads clearly on a standard linear scale?",
        options: [
          "Because $\\rho E$ becomes undefined inside boundary layers whenever $y^+ \\le 1$",
          "Because $\\nu_t$ is strictly constant everywhere across both quiet air and turbulent shear cores",
          "Because $\\nu_t$ stays near molecular viscosity in quiet air yet spikes hundreds to thousands of times higher inside wakes, creating a multi-decade heavy tail",
          "Because $\\nu_t$ can only take negative values along solid no-slip surfaces"
        ],
        correctIndex: 2,
        hint: "Compare how many factors of ten the orange histogram spans versus how tightly the blue energy bars cluster.",
        explanation:
          "Total energy $\\rho E$ varies smoothly within a narrow bounded band, whereas eddy viscosity $\\nu_t$ jumps by two to four orders of magnitude between quiet freestream cells and turbulent wake cores. Logarithmic bins prevent the vast majority of low-$\\nu_t$ cells from collapsing against zero."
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
      title: "Computing Supersonic Mach Cone Angle",
      question:
        "A supersonic wind tunnel streams air past a tiny pressure probe at $\\mathrm{Ma} = 2.0$. Using the acoustic cone geometry $\\sin\\mu = 1 / \\mathrm{Ma}$, what half-angle $\\mu$ does the trailing Mach cone form?",
      options: [
        "$\\mu = 60^\\circ$, because $\\cos 60^\\circ = 1/2$ sets the downstream sweep",
        "$\\mu = 30^\\circ$, because $\\sin 30^\\circ = 1/2$ matches the ratio of sound speed $a$ to flow speed $U$",
        "$\\mu = 90^\\circ$, because acoustic waves always travel straight sideways across any supersonic stream",
        "$\\mu = 15^\\circ$, because the sine of the cone angle falls as $1 / \\mathrm{Ma}^2$"
      ],
      correctIndex: 1,
      hint: "Think of the right triangle formed in one second: a sound ring grows radius $a$ while the wind sweeps its center downstream by distance $U$.",
      explanation:
        "In time $\\Delta t$, a sound wave expands to radius $a\\Delta t$ while the stream carries its center downstream by $U\\Delta t$. The tangent ray satisfies $\\sin\\mu = a / U = 1 / \\mathrm{Ma}$. At $\\mathrm{Ma} = 2.0$, $\\sin\\mu = 0.5$ yields $\\mu = 30^\\circ$, and higher Mach numbers fold the cone even narrower.",
      presetPatch: { mode: "mach", mach: 2.0, camber: 0.2, yLog: 0.0, reynoldsExp: 6.5 },
      visibleLayers: ["acoustic"],
      hudIndices: [0, 2]
    },
    {
      id: "lab11-q2-normal-shock-jump",
      title: "Physical Jumps Across a Standing Normal Shock",
      question:
        "Supersonic gas inside a choked turbine exit passes through a stationary normal shock. How do static pressure $p$, local Mach number $\\mathrm{Ma}$, and stagnation pressure $p_0$ change from upstream (1) to downstream (2)?",
      options: [
        "Static pressure drops sharply, the flow accelerates faster, and stagnation pressure increases",
        "All three quantities stay identical because Rankine-Hugoniot conserves total energy",
        "Static pressure jumps upward, Mach drops subsonic ($\\mathrm{Ma}_2 < 1$), and usable stagnation pressure drops irreversibly ($p_{02} < p_{01}$)",
        "Static pressure jumps upward while the flow remains supersonic ($\\mathrm{Ma}_2 > 1$) with zero entropy gain"
      ],
      correctIndex: 2,
      hint: "Recall how an irreversible normal shock differs from smooth, frictionless isentropic compression.",
      explanation:
        "Across a standing normal shock, supersonic flow decelerates abruptly to subsonic speed ($\\mathrm{Ma}_2 < 1$), converting kinetic energy into higher static pressure ($p_2 > p_1$) and temperature. Because shock compression is thermodynamically irreversible, entropy increases and usable stagnation pressure falls ($p_{02} < p_{01}$).",
      presetPatch: { mode: "mach", mach: 0.72, camber: 0.32, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["acoustic", "shock"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab11-q3-yplus-formula",
      title: "Scaling First Cell Height at High Reynolds Number",
      question:
        "An aircraft accelerates so the wing's Reynolds number $\\mathrm{Re}$ climbs sharply, raising wall shear stress $\\tau_w$ and friction velocity $u_\\tau$. To keep a wall-resolved mesh at $y^+ = 1$, how must the physical first cell height $\\Delta y_1$ change?",
      options: [
        "It can stay fixed at a coarse uniform cubic voxel size because wall friction is independent of grid spacing",
        "It must grow thicker in direct proportion to freestream speed $U$",
        "It only needs adjustment far downstream in the wake rather than along the solid wall",
        "It must shrink much thinner because $y^+ = y u_\\tau / \\nu$ rises whenever $u_\\tau$ increases"
      ],
      correctIndex: 3,
      hint: "Solve $y^+ = y u_\\tau / \\nu = 1$ for physical wall height $y$ when friction velocity $u_\\tau$ grows larger.",
      explanation:
        "Higher Reynolds number raises wall shear stress $\\tau_w$ and friction velocity $u_\\tau = \\sqrt{\\tau_w / \\rho}$. Keeping $y^+ = y u_\\tau / \\nu \\le 1$ forces physical height $y = \\nu / u_\\tau$ down into single microns, which drives extreme anisotropic cell stretching along high-Reynolds-number wings.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.8 },
      visibleLayers: ["bl_grid"],
      hudIndices: [0, 1, 3]
    },
    {
      id: "lab11-q4-wall-law",
      title: "Viscous Sublayer vs Log-Law Physics",
      question:
        "A near-wall probe measures flow right against a smooth no-slip blade surface inside the viscous sublayer ($y^+ \\le 5$). Which velocity relation describes $u^+(y^+)$ in that thin molecular-shear zone?",
      options: [
        "The linear viscous sublayer profile $u^+ \\approx y^+$, because solid walls damp out turbulent eddies so molecular viscosity dominates",
        "The logarithmic law $u^+ \\approx (1/0.41)\\ln y^+ + 5.2$, which applies all the way down to $y^+ = 0$",
        "A flat uniform profile $u = U_\\infty$ right down to the solid metal wall",
        "A reversed negative velocity $u^+ < 0$ on every attached flat plate"
      ],
      correctIndex: 0,
      hint: "At the solid surface ($y = 0$), turbulent eddies die out and sticky molecular shear creates a constant velocity slope.",
      explanation:
        "Within $y^+ \\le 5$, the solid wall suppresses turbulent velocity fluctuations, leaving pure molecular viscosity with nearly constant shear stress and a linear profile $u^+ = y^+$. Further out ($y^+ \\ge 30$), turbulent eddies dominate momentum transport and yield the logarithmic law of the wall.",
      presetPatch: { mode: "yplus", mach: 0.45, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["bl_grid"],
      hudIndices: [0, 1]
    },
    {
      id: "lab11-q5-strouhal-wake",
      title: "Predicting Vortex Shedding Frequency From Strouhal Number",
      question:
        "Wind blows at $U_\\infty = 20\\text{ m/s}$ past a cylindrical strut of diameter $D = 0.10\\text{ m}$. If the Von Karman vortex street sheds near $\\mathrm{St} = f D / U_\\infty \\approx 0.20$, roughly what shedding frequency $f$ pushes sideways on the strut?",
      options: [
        "$f \\approx 4\\text{ Hz}$",
        "$f \\approx 200\\text{ Hz}$",
        "$f \\approx 40\\text{ Hz}$",
        "$f \\approx 0.04\\text{ Hz}$"
      ],
      correctIndex: 2,
      hint: "Rearrange $\\mathrm{St} = f D / U_\\infty$ to solve for $f = \\mathrm{St} \\cdot U_\\infty / D$.",
      explanation:
        "Solving $\\mathrm{St} = f D / U_\\infty$ for frequency gives $f = (0.20 \\times 20) / 0.10 = 40\\text{ Hz}$. Notice that doubling wind speed or halving strut diameter doubles the shedding pitch, which explains why thin power lines hum at audible tones in strong wind.",
      presetPatch: { mode: "yplus", mach: 0.55, camber: 0.2, yLog: 0.0, reynoldsExp: 6.3 },
      visibleLayers: ["wake", "nut_hist"],
      hudIndices: [2, 3]
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-turbine-blade",
      slideId: "intro-1-turbine-blade",
      title: "Quasi-1D Continuity and Turbine Cascade Accelerations",
      category: "theory",
      formula:
        "\\dot{m} = \\rho(x)\\, U(x)\\, A(x) = \\text{const}, \\qquad \\frac{d\\rho}{\\rho} + \\frac{dU}{U} + \\frac{dA}{A} = 0",
      markdown:
        "In a steady turbine blade passage with cross-sectional area $A(x)$, mass conservation fixes the mass flow rate $\\dot{m} = \\rho U A$ at every axial slice [@anderson2010]. Taking logarithmic differentials splits area squeezing into a density response $d\\rho/\\rho$ and a velocity response $dU/U$. At low speeds ($\\mathrm{Ma} < 0.3$), density stays nearly constant ($d\\rho \\approx 0$) so narrowing $A$ speeds up the stream directly; at high Mach numbers, compressibility couples density and speed nonlinearly [@dixon2014turbo].",
      citations: ["anderson2010", "dixon2014turbo"]
    },
    {
      id: "dd-intro-2-mach-sound",
      slideId: "intro-2-mach-sound",
      title: "Thermodynamic Speed of Sound and Elliptic Characteristic Reach",
      category: "theory",
      formula:
        "a = \\sqrt{\\left(\\frac{\\partial p}{\\partial \\rho}\\right)_s} = \\sqrt{\\gamma R T}, \\qquad \\lambda_\\pm = u \\pm a",
      markdown:
        "Small pressure waves travel isentropically at speed $a = \\sqrt{\\gamma R T}$, where $\\gamma = 1.4$ for diatomic air and $R = 287\\text{ J/(kg}\\cdot\\text{K)}$ [@anderson2010]. Along a 1D streamline, acoustic characteristics move at speeds $u + a$ and $u - a$. Whenever $u < a$ ($\\mathrm{Ma} < 1$), $u - a$ is negative, so one characteristic family runs upstream against the stream. That two-way propagation makes steady subsonic flow elliptic, requiring boundary conditions both upstream and downstream [@leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-intro-3-mach-cone",
      slideId: "intro-3-mach-cone",
      title: "Compressible Navier-Stokes in Conservative Flux Form",
      category: "theory",
      formula:
        "\\frac{\\partial}{\\partial t}\\begin{bmatrix}\\rho\\\\\\rho\\mathbf{u}\\\\\\rho E\\end{bmatrix} + \\nabla\\cdot\\begin{bmatrix}\\rho\\mathbf{u}\\\\\\rho\\mathbf{u}\\otimes\\mathbf{u}+p\\mathbf{I}-\\boldsymbol{\\tau}\\\\(\\rho E+p)\\mathbf{u}-\\boldsymbol{\\tau}\\cdot\\mathbf{u}+\\mathbf{q}\\end{bmatrix} = 0",
      markdown:
        "When $\\mathrm{Ma} > 1$, both acoustic characteristics $u \\pm a$ point strictly downstream and all pressure disturbances stay inside the Mach cone $\\sin\\mu = 1/\\mathrm{Ma}$ [@anderson2010]. Solving the PDE in **conservative variables** $U = [\\rho, \\rho\\mathbf{u}, \\rho E]^\\top$ ensures finite-volume face fluxes telescope exactly across discontinuities, guaranteeing the Lax-Wendroff theorem yields physically correct shock speeds rather than spurious weak solutions [@leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-intro-4-throat-shock",
      slideId: "intro-4-throat-shock",
      title: "Choked Mass Flow and Irreversible Shock Entropy Jump",
      category: "theory",
      formula:
        "\\frac{p_{02}}{p_{01}} = \\exp\\!\\left(-\\frac{\\Delta s}{R}\\right) < 1, \\qquad \\left(\\frac{A}{A^*}\\right)^2 = \\frac{1}{\\mathrm{Ma}^2}\\left[\\frac{2}{\\gamma+1}\\left(1 + \\frac{\\gamma-1}{2}\\mathrm{Ma}^2\\right)\\right]^{\\frac{\\gamma+1}{\\gamma-1}}",
      markdown:
        "In a converging-diverging VKI-LS59 cascade, sonic choking fixes the critical throat area $A^*$ where $\\mathrm{Ma} = 1$, capping mass flux regardless of downstream pressure drops [@dixon2014turbo]. Across the standing normal shock in the diverging exit, the second law of thermodynamics enforces $\\Delta s = s_2 - s_1 > 0$ for $\\mathrm{Ma}_1 > 1$. Because stagnation temperature $T_0$ stays constant in adiabatic shock jumps, entropy rise translates directly into an irreversible loss of stagnation pressure $p_{02}/p_{01} = e^{-\\Delta s/R}$ [@anderson2010].",
      citations: ["anderson2010", "dixon2014turbo"]
    },
    {
      id: "dd-intro-5-yplus-wall",
      slideId: "intro-5-yplus-wall",
      title: "Inner Viscous Length Scale and Boundary-Layer Scaling",
      category: "theory",
      formula:
        "\\delta_\\nu = \\frac{\\nu}{u_\\tau}, \\qquad u_\\tau = \\sqrt{\\frac{\\tau_w}{\\rho}}, \\qquad C_f \\approx 0.058\\,\\mathrm{Re}_x^{-1/5}",
      markdown:
        "Near a no-slip wall, viscous length scale $\\delta_\\nu = \\nu / u_\\tau$ shrinks roughly as $\\mathrm{Re}^{-0.9}$ for turbulent boundary layers [@pope2000]. At $\\mathrm{Re} = 2 \\times 10^6$ on a `0.1` m blade chord, $\\delta_\\nu$ drops to about one micrometer, whereas the outer chord is `100,000` times larger. Resolving $y^+ = y / \\delta_\\nu \\le 1$ therefore requires extreme cell aspect ratios (often `100:1` to `800:1`) in prism inflation layers hugging the solid wall [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-intro-6-wake-vortex",
      slideId: "intro-6-wake-vortex",
      title: "Shear-Layer Rollup and Roshko's Strouhal Correlation",
      category: "theory",
      formula:
        "\\mathrm{St}(\\mathrm{Re}) = \\frac{f D}{U_\\infty} \\approx 0.198\\left(1 - \\frac{19.7}{\\mathrm{Re}}\\right) \\quad (\\mathrm{Re} \\gtrsim 100)",
      markdown:
        "Above the critical Hopf bifurcation near $\\mathrm{Re} \\approx 47$, the symmetric pair of eddies behind a circular cylinder becomes linearly unstable and transitions into alternating Von Karman vortex shedding [@pope2000]. Across three decades of subcritical Reynolds numbers ($300 < \\mathrm{Re} < 2 \\times 10^5$), the Strouhal number stays remarkably flat near $\\mathrm{St} \\approx 0.20$. Accurate unsteady CFD captures both the mean base-pressure drag and the oscillating lift spectrum that excites structural resonance [@ferziger2020].",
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
        "Because acoustic eigenvalues $u \\pm a$ reverse sign across $\\mathrm{Ma} = 1$, centered finite differences create violent oscillations in supersonic flow. Godunov and Roe Riemann solvers split interface fluxes by eigenvalue sign so supersonic information flows strictly from upstream to downstream [@leveque2002]. Recovering static pressure $p$ from conservative state $U = [\\rho, \\rho u, \\rho v, \\rho E]$ subtracts kinetic energy from total energy $\\rho E$, making high-precision conservation vital at low Mach or high-speed shocks [@anderson2010].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-step-2-mach-shocks",
      slideId: "mach-shocks",
      title: "Area-Mach Sign Reversal and Rankine-Hugoniot Derivation",
      category: "theory",
      formula:
        "(\\mathrm{Ma}^2 - 1)\\frac{dU}{U} = \\frac{dA}{A}, \\qquad \\frac{p_2}{p_1} = 1 + \\frac{2\\gamma}{\\gamma+1}(\\mathrm{Ma}_1^2 - 1)",
      markdown:
        "Combining steady continuity ($d\\rho/\\rho + dU/U + dA/A = 0$), Euler momentum ($dp = -\\rho U\\,dU$), and isentropic sound speed ($dp/d\\rho = a^2$) yields $(\\mathrm{Ma}^2 - 1)\\,dU/U = dA/A$ [@anderson2010]. For $\\mathrm{Ma} > 1$, density rises so rapidly under compression that narrowing area ($dA < 0$) forces velocity to drop ($dU < 0$). Across a standing normal shock, integrating the conservative jump conditions $[\\rho u] = 0$, $[\\rho u^2 + p] = 0$, and $[h + u^2/2] = 0$ produces the exact Rankine-Hugoniot pressure jump without assuming smoothness [@leveque2002].",
      citations: ["anderson2010", "leveque2002"]
    },
    {
      id: "dd-bridge-3a-wall-units",
      slideId: "bridge-3a-wall-units",
      title: "Prandtl's Mixing-Length Derivation of the Law of the Wall",
      category: "theory",
      formula:
        "\\tau_w = \\mu\\frac{du}{dy} - \\rho\\overline{u'v'}, \\qquad \\frac{du^+}{dy^+} = \\frac{1}{\\kappa y^+} \\implies u^+ = \\frac{1}{\\kappa}\\ln y^+ + B",
      markdown:
        "Inside the constant-stress wall layer, total shear $\\tau_w$ splits into molecular viscosity $\\mu\\,du/dy$ and turbulent Reynolds stress $-\\rho\\overline{u'v'}$ [@pope2000]. Very close to the wall ($y^+ \\le 5$), fluctuations vanish so $\\mu\\,du/dy = \\tau_w$ integrates directly to $u^+ = y^+$. In the inertial overlap layer ($y^+ \\ge 30$), eddy size scales linearly with wall distance ($\\ell_m = \\kappa y$), giving $du^+/dy^+ = 1/(\\kappa y^+)$ and integrating to the universal logarithmic law with von Karman constant $\\kappa \\approx 0.41$ and $B \\approx 5.2$ [@pope2000].",
      citations: ["pope2000"]
    },
    {
      id: "dd-bridge-3b-canvas-vs-inspector",
      slideId: "bridge-3b-canvas-vs-inspector",
      title: "Inflation Prism Layers vs Wall-Modeled Meshes in Production CFD",
      category: "systems",
      formula:
        "\\Delta y_k = \\Delta y_1 \\cdot r^{k-1} \\quad (r \\in [1.10, 1.25]), \\qquad N_{\\text{prism}} \\approx 25\\text{ to }45",
      markdown:
        "Industrial finite-volume meshes wrap curved CAD surfaces in `25` to `45` geometrically expanding prism layers with growth ratio $r \\approx 1.15$ to `1.20` before transitioning to outer tetrahedra [@ferziger2020]. That strategy keeps first-cell $y^+ \\le 1$ while preventing cell counts from exploding across the far field. High cell aspect ratios tighten the acoustic CFL time-step limit, forcing practical solvers to use implicit time integration or dual time stepping near walls [@ferziger2020].",
      citations: ["ferziger2020"]
    },
    {
      id: "dd-step-3-yplus-boundary",
      slideId: "yplus-boundary",
      title: "Why Uniform Voxel Grids Fail Without Wall Functions or Stretching",
      category: "systems",
      formula:
        "N_{\\text{iso,3D}} \\propto \\left(\\frac{L}{\\Delta y_1}\\right)^3 \\sim \\mathrm{Re}^{2.7} \\gg N_{\\text{stretched}}",
      markdown:
        "Resolving $y^+ = 1$ with isotropic cubic voxels everywhere scales total 3D cell count roughly as $\\mathrm{Re}^{2.7}$, turning a single wing at $\\mathrm{Re} = 10^7$ into trillions of cells [@pope2000]. Placing a coarse cell center past $y^+ = 300$ avoids that memory wall only by skipping the entire inner layer, which breaks wall shear and separation predictions unless coupled to a calibrated wall function or immersed-boundary wall model. This exact geometric stiffness motivates the stretched-mesh neural operators in Lab `1.2` [@ferziger2020].",
      citations: ["pope2000", "ferziger2020"]
    },
    {
      id: "dd-bridge-4a-rans-nut",
      slideId: "bridge-4a-rans-nut",
      title: "Boussinesq Hypothesis and the Spalart-Allmaras Transport Equation",
      category: "theory",
      formula:
        "-\\overline{u'_i u'_j} = 2\\nu_t S_{ij} - \\frac{2}{3}k\\,\\delta_{ij}, \\qquad \\nu_t = \\tilde{\\nu}\\,f_{v1}(\\chi), \\quad \\chi = \\frac{\\tilde{\\nu}}{\\nu}",
      markdown:
        "RANS closures apply the Boussinesq hypothesis, modeling turbulent Reynolds stresses as proportional to mean strain rate $S_{ij}$ via a scalar eddy viscosity $\\nu_t$ [@pope2000]. The one-equation Spalart-Allmaras model evolves a working variable $\\tilde{\\nu}$ with damping function $f_{v1} = \\chi^3 / (\\chi^3 + c_{v1}^3)$, ensuring $\\nu_t$ decays rapidly as $(y^+)^3$ inside the viscous sublayer while climbing to $10^2$ to $10^3$ times molecular viscosity inside separated wakes [@ferziger2020].",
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
        "Because Spalart-Allmaras eddy viscosity spans four orders of magnitude between laminar freestream regions and shedding vortex cores, unweighted L2 regression losses on raw $\\nu_t$ are dominated by a tiny fraction of peak wake cells while ignoring near-wall accuracy [@jia2026conformal]. Modern 3D neural CFD pipelines train in log-transformed variables $\\ln(1 + \\nu_t/\\nu)$ and wrap predictions in distribution-free conformal prediction bands to quantify local wake uncertainty reliably [@jia2026conformal; @pope2000].",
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
