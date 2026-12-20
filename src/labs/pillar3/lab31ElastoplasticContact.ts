import React from "react";
import {
  clamp,
  drawArrow,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawRoundedBox,
  hasLayer,
  isHandleFocused,
  PALETTE
} from "../../components/canvasPrimitives";
import {
  buildDeformationGradient,
  computeExplicitCfl,
  evaluateContinuum,
  initExplicitWaveBar,
  mat2Identity,
  mat2Vec,
  solveSignoriniCoulomb,
  stepExplicitWaveBar,
  type ContinuumState,
  type ExplicitWaveBarState,
  type Mat2,
  type SignoriniState
} from "../../sim/contactCrash";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const h = React.createElement;

export interface HysteresisPoint {
  strain: number;
  stress: number;
  yielded: boolean;
}

export interface Lab31Sim {
  // Continuum patch parameters
  stretchX: number;
  stretchY: number;
  shear: number;
  angleRad: number;
  Fp: Mat2;
  hysteresis: HysteresisPoint[];
  // Contact block parameters
  weightN: number;
  appliedFx: number;
  appliedFy: number;
  slipOffset: number;
  waveBar: ExplicitWaveBarState;
  lastDtRatio: number;
  lastShowSecondary: boolean;
}

function getPatchGeometry(safe: SafeRect, showSecondary = true) {
  const pad = 16;
  const ax = safe.x + pad;
  const ay = safe.y + pad;
  const aw = Math.max(240, safe.w - pad * 2);
  const ah = Math.max(200, safe.h - pad * 2);

  const twoCol = showSecondary && aw >= 520;
  const stacked = showSecondary && !twoCol;
  const topH = stacked ? Math.max(120, Math.round(ah * 0.54)) : ah;
  const leftW = twoCol ? Math.round(aw * 0.62) : aw;
  const rightW = twoCol ? aw - leftW - 12 : aw;
  const rightX = twoCol ? ax + leftW + 12 : ax;
  const rightY = stacked ? ay + topH + 10 : ay;
  const rightH = stacked ? Math.max(96, ah - topH - 10) : ah;
  const patchCenter = {
    x: ax + leftW * 0.5,
    y: ay + 36 + (topH - 36) * 0.56
  };
  const halfSize = clamp(Math.min(leftW, topH - 60) * 0.23, 30, 86);
  const rotRadius = halfSize * 1.62;

  return {
    ax,
    ay,
    aw,
    ah,
    twoCol,
    stacked,
    topH,
    leftW,
    rightX,
    rightY,
    rightW,
    rightH,
    patchCenter,
    halfSize,
    rotRadius
  };
}

function getContactGeometry(safe: SafeRect) {
  const pad = 16;
  const ax = safe.x + pad;
  const ay = safe.y + pad;
  const aw = Math.max(240, safe.w - pad * 2);
  const ah = Math.max(200, safe.h - pad * 2);

  const groundY = ay + ah * 0.67;
  const blockW = clamp(aw * 0.2, 86, 132);
  const blockH = clamp(ah * 0.17, 56, 82);
  const centerX = ax + aw * 0.48;
  const forceScale = clamp(Math.min(aw, ah) * 0.00125, 0.45, 0.95);

  return { ax, ay, aw, ah, groundY, blockW, blockH, centerX, forceScale };
}

function evalCurrentContinuum(sim: Lab31Sim, params: LabParams): ContinuumState {
  const F = buildDeformationGradient({
    stretchX: sim.stretchX,
    stretchY: sim.stretchY,
    shear: sim.shear,
    angleRad: sim.angleRad
  });
  const sigmaY = Number(params.sigmaY ?? 48);
  return evaluateContinuum(F, 210, 0.3, sigmaY, sim.Fp);
}

function evalCurrentContact(sim: Lab31Sim, params: LabParams): SignoriniState {
  return solveSignoriniCoulomb({
    weightN: sim.weightN,
    appliedFx: sim.appliedFx,
    appliedFy: sim.appliedFy,
    mu: Number(params.mu ?? 0.45)
  });
}

function recordHysteresis(sim: Lab31Sim, cState: ContinuumState): void {
  const signedStrain = cState.logAxialStrain;
  const signedStress = cState.axialStress;
  const last = sim.hysteresis[sim.hysteresis.length - 1];
  if (
    !last ||
    Math.hypot(last.strain - signedStrain, (last.stress - signedStress) / 100) > 0.008
  ) {
    sim.hysteresis.push({
      strain: signedStrain,
      stress: signedStress,
      yielded: cState.yielded
    });
    if (sim.hysteresis.length > 140) sim.hysteresis.shift();
  }
}

function formatWaveAmp(ampM: number): string {
  if (!Number.isFinite(ampM) || ampM > 1e6) return `${ampM.toExponential(1)} m`;
  if (ampM >= 0.1) return `${ampM.toFixed(2)} m`;
  if (ampM >= 1e-3) return `${(ampM * 1e3).toFixed(2)} mm`;
  return `${(ampM * 1e6).toFixed(1)} um`;
}

const Lab31Inspector: React.FC<LabInspectorProps<Lab31Sim>> = ({
  sim,
  params,
  setParam,
  bump
}) => {
  const mode = String(params.mode ?? "continuum");
  const sigmaY = Number(params.sigmaY ?? 48);
  const mu = Number(params.mu ?? 0.45);
  const dtRatio = Number(params.dtRatio ?? 0.65);

  if (mode === "contact") {
    const c = evalCurrentContact(sim, params);
    const W = 276;
    const H = 136;
    const ox = 46;
    const oy = 104;
    const maxG = 0.25;
    const maxLam = 240;
    const px = ox + clamp(c.gap / maxG, 0, 1) * 195;
    const py = oy - clamp(c.lambdaN / maxLam, 0, 1) * 80;
    const regColor =
      c.regime === "LIFT_OFF"
        ? PALETTE.blue
        : c.regime === "STICK"
        ? PALETTE.green
        : PALETTE.orange;

    return h(
      "div",
      { style: { display: "flex", flexDirection: "column", gap: 8 } },
      h(
        "svg",
        { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto", display: "block" } },
        h("rect", {
          x: 1,
          y: 1,
          width: W - 2,
          height: H - 2,
          rx: 8,
          fill: "#f8fafc",
          stroke: PALETTE.line
        }),
        h(
          "text",
          {
            x: 12,
            y: 16,
            fontSize: 10,
            fontWeight: 700,
            fill: PALETTE.ink,
            fontFamily: "ui-monospace, monospace"
          },
          "Signorini L-Curve: 0 <= g _|_ lam_n >= 0"
        ),
        // L-shaped complementarity manifold (g = 0 axis and lam_n = 0 axis)
        h("line", {
          x1: ox,
          y1: oy,
          x2: ox + 205,
          y2: oy,
          stroke: PALETTE.blue,
          strokeWidth: 3.5,
          strokeLinecap: "round"
        }),
        h("line", {
          x1: ox,
          y1: oy,
          x2: ox,
          y2: oy - 82,
          stroke: PALETTE.green,
          strokeWidth: 3.5,
          strokeLinecap: "round"
        }),
        h(
          "text",
          { x: ox - 6, y: oy - 72, textAnchor: "end", fontSize: 9, fill: PALETTE.sub },
          "lam_n"
        ),
        h(
          "text",
          { x: ox + 204, y: oy + 15, textAnchor: "end", fontSize: 9, fill: PALETTE.sub },
          "gap g >= 0"
        ),
        h("circle", {
          cx: px,
          cy: py,
          r: 5.5,
          fill: regColor,
          stroke: "#fff",
          strokeWidth: 1.8
        }),
        h(
          "text",
          {
            x: Math.min(px + 10, W - 92),
            y: Math.max(32, py - 6),
            fontSize: 9.5,
            fontWeight: 700,
            fill: regColor,
            fontFamily: "ui-monospace, monospace"
          },
          `${c.regime} (g*lam_n=0)`
        )
      ),
      h(
        "div",
        {
          style: {
            display: "flex",
            flexDirection: "column",
            gap: 4,
            fontSize: 11,
            color: PALETTE.sub
          }
        },
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", null, `Friction Cone |lam_t| <= ${mu.toFixed(2)} lam_n`),
          h(
            "b",
            { style: { color: c.regime === "SLIP" ? PALETTE.orange : PALETTE.ink } },
            `${(c.coneRatio * 100).toFixed(0)}%`
          )
        ),
        h(
          "div",
          {
            style: {
              height: 7,
              borderRadius: 99,
              background: PALETTE.soft,
              overflow: "hidden",
              border: `1px solid ${PALETTE.line}`
            }
          },
          h("div", {
            style: {
              width: `${Math.min(100, c.coneRatio * 100)}%`,
              height: "100%",
              background: c.regime === "SLIP" ? PALETTE.orange : PALETTE.green
            }
          })
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between", marginTop: 2 } },
          h("span", null, "Explicit CFL Ratio dt / dt_cfl"),
          h(
            "b",
            { style: { color: dtRatio > 1 ? PALETTE.red : PALETTE.green } },
            `${dtRatio.toFixed(2)}x ${dtRatio > 1 ? "(UNSTABLE)" : "(OK)"}`
          )
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", null, "3-Node Wave Bar ||u||_inf"),
          h(
            "b",
            {
              style: {
                color: sim.waveBar.amplitudeM > 1e-3 ? PALETTE.red : PALETTE.blue,
                fontFamily: "ui-monospace, monospace"
              }
            },
            formatWaveAmp(sim.waveBar.amplitudeM)
          )
        )
      )
    );
  }

  // Continuum Hysteresis Loop SVG: continuous ln(lambda_1) vs axial stress
  const cState = evalCurrentContinuum(sim, params);
  const W = 276;
  const H = 142;
  const cx = 138;
  const cy = 76;
  const sxScale = 210;
  const syScale = 0.42;

  const toSvg = (strain: number, stress: number) => ({
    x: clamp(cx + strain * sxScale, 16, W - 16),
    y: clamp(cy - stress * syScale, 20, H - 18)
  });

  const pathD = sim.hysteresis
    .map((pt, idx) => {
      const p = toSvg(pt.strain, pt.stress);
      return `${idx === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
    })
    .join(" ");

  const curStrain = cState.logAxialStrain;
  const curStress = cState.axialStress;
  const curPt = toSvg(curStrain, curStress);
  const yYieldTop = clamp(cy - sigmaY * syScale, 20, H - 18);
  const yYieldBot = clamp(cy + sigmaY * syScale, 20, H - 18);

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    h(
      "svg",
      { viewBox: `0 0 ${W} ${H}`, style: { width: "100%", height: "auto", display: "block" } },
      h("rect", {
        x: 1,
        y: 1,
        width: W - 2,
        height: H - 2,
        rx: 8,
        fill: "#f8fafc",
        stroke: PALETTE.line
      }),
      h("line", { x1: 14, y1: cy, x2: W - 14, y2: cy, stroke: PALETTE.line }),
      h("line", { x1: cx, y1: 16, x2: cx, y2: H - 14, stroke: PALETTE.line }),
      h("line", {
        x1: 14,
        y1: yYieldTop,
        x2: W - 14,
        y2: yYieldTop,
        stroke: PALETTE.orange,
        strokeDasharray: "4 3",
        strokeWidth: 1.2
      }),
      h("line", {
        x1: 14,
        y1: yYieldBot,
        x2: W - 14,
        y2: yYieldBot,
        stroke: PALETTE.orange,
        strokeDasharray: "4 3",
        strokeWidth: 1.2
      }),
      h(
        "text",
        { x: 18, y: 14, fontSize: 9.5, fontWeight: 700, fill: PALETTE.ink },
        "Axial Stress vs ln(lambda_1)"
      ),
      h(
        "text",
        { x: W - 16, y: yYieldTop - 3, textAnchor: "end", fontSize: 8.5, fill: PALETTE.orange },
        `+sigma_y (${sigmaY} MPa)`
      ),
      pathD
        ? h("path", {
            d: pathD,
            fill: "none",
            stroke: PALETTE.blue,
            strokeWidth: 2,
            strokeLinejoin: "round"
          })
        : null,
      h("circle", {
        cx: curPt.x,
        cy: curPt.y,
        r: 4.5,
        fill: cState.yielded ? PALETTE.orange : PALETTE.blue,
        stroke: "#fff",
        strokeWidth: 1.6
      })
    ),
    h(
      "div",
      { style: { display: "flex", gap: 6 } },
      h(
        "button",
        {
          type: "button",
          className: "pe-ghost-btn",
          style: { flex: 1 },
          onClick: () => {
            sim.stretchX = 0;
            sim.stretchY = 0;
            sim.shear = 0;
            const c = evalCurrentContinuum(sim, params);
            recordHysteresis(sim, c);
            bump?.();
          }
        },
        "Unload (F = R)"
      ),
      h(
        "button",
        {
          type: "button",
          className: "pe-ghost-btn",
          style: { flex: 1 },
          onClick: () => {
            sim.stretchX = 0;
            sim.stretchY = 0;
            sim.shear = 0;
            sim.angleRad = 0;
            sim.Fp = mat2Identity();
            sim.hysteresis = [];
            setParam("mode", "continuum");
            bump?.();
          }
        },
        "Clear Dent F_p"
      )
    )
  );
};

export const lab31ElastoplasticContact: LabDefinition<Lab31Sim> = {
  slug: "elastoplasticity-contact",
  code: "3.1",
  pillarId: "pillar3",
  title: "Deformation, von Mises Yield & Hard Contact",
  shortTitle: "Plasticity & Contact",
  subtitle:
    "Finite strain invariance E vs linearized strain, J2 radial return F = F_e F_p, Signorini-Coulomb cones, and explicit CFL wave limits.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "deform",
  controlsSummary:
    "Drag corner handle to stretch/shear, orbit handle to rotate, or force tip in Contact mode.",
  landmarkPapers: ["simo1998", "acary2008", "todorov2012mujoco", "warp2022"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-1-hook",
      kicker: "Continuum Mechanics",
      title: "Separating Rigid Spin, True Stretch, and Permanent Denting",
      body: "Imagine turning a square rubber eraser 45° on a desk without squeezing it, then bending a steel bracket until it stays dented. On screen is a blue `4×4` deformable block inside its dashed gray rest square alongside live strain readouts. Mechanics solvers must separate rigid spin (zero true stress!) from real stretch, detect permanent yielding, and block colliding surfaces from overlapping.",
      callout: "Spinning a solid rigidly creates zero real stretch; bending past the material yield limit leaves lasting deformation.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 48,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: false
      },
      visibleLayers: ["patch"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.48, ny: 0.52 }
    },
    {
      id: "intro-2-yield-guide",
      kicker: "Visual Guide",
      title: "Reading the Deformed Grid, F = F_e F_p, and the Yield Ellipse",
      body: "On the left, the dashed gray square is the unstressed block, while the solid grid tracks current shape via deformation gradient `F` (a matrix mapping rest edges to deformed edges). Total deformation splits into reversible spring stretch times permanent dent (`F = F_e F_p`). On the right, the purple ellipse is the von Mises yield limit `σ_y`: inside it, `F_e` springs back. Crossing it triggers **J2 radial return** (scaling trial stress back onto the ellipse), locking permanent plastic dent `F_p` (orange fill, purple ghost).",
      callout: "Staying inside the purple ellipse means reversible elastic stretch; crossing it leaves a permanent plastic dent F_p.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 38,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: true
      },
      visibleLayers: ["patch", "yieldEllipse"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.12, nx: 0.65, ny: 0.48 }
    },
    {
      id: "intro-3-contact-cone",
      kicker: "Surface Interfaces",
      title: "Hard Contact: Non-Penetration and the Coulomb Friction Cone",
      body: "Switch to the steel block resting on a rigid floor. Two laws govern solid contact: **Signorini complementarity** enforces non-penetration (`g ≥ 0`), no adhesive glue (`λ_n ≥ 0`), and `g · λ_n = 0` (force acts only when gap is closed). **Coulomb friction** caps sideways grip `|λ_t| ≤ μ · λ_n`. The shaded triangle beneath the block draws that friction cone: green reaction arrows inside stay stuck, while orange arrows pinned to the cone wall break free and slip.",
      callout: "Green arrows inside the shaded wedge stay locked in static grip; orange arrows touching the cone wall break free and slide.",
      presetPatch: {
        mode: "contact",
        sigmaY: 48,
        mu: 0.4,
        dtRatio: 0.7,
        showGhost: true
      },
      visibleLayers: ["contact"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: true,
      camera: { scale: 1.14, nx: 0.48, ny: 0.56 }
    },
    {
      id: "intro-4-cfl-speed",
      kicker: "Wave Speed & Time",
      title: "Acoustic Wave Speed and the Explicit CFL Ceiling",
      body: "Hammering real steel launches an actual sound wave at `c_wave = √(E/ρ)` (~5,170 m/s). Explicit time steppers update nodes using only immediate neighbors, so the **CFL limit** forbids stepping past one element per wave transit (`Δt_cfl = Δx / c_wave`). Stepping above `1.0x` causes a **purely numerical blowup** (the real steel bar stays intact!). Implicit **LCP** (Linear Complementarity Problem) solvers solve coupled contact equations together to step safely larger.",
      callout: "Keep dt / dt_cfl below 1.00x in explicit solvers, or switch to implicit Newton/LCP equations to step safely farther.",
      presetPatch: {
        mode: "contact",
        sigmaY: 48,
        mu: 0.45,
        dtRatio: 0.85,
        showGhost: true
      },
      visibleLayers: ["contact", "cfl"],
      focusHandles: [],
      hudIndices: [4, 2],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    mode: "continuum",
    sigmaY: 48,
    mu: 0.45,
    dtRatio: 0.65,
    showGhost: true
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Interactive Sheet Mode",
      options: [
        { value: "continuum", label: "Continuum & Yield" },
        { value: "contact", label: "Signorini Contact" }
      ]
    },
    {
      kind: "slider",
      key: "sigmaY",
      label: "von Mises Yield sigma_y",
      min: 15,
      max: 120,
      step: 5,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "continuum") === "continuum"
    },
    {
      kind: "slider",
      key: "mu",
      label: "Friction Coeff mu",
      min: 0.05,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "continuum") === "contact"
    },
    {
      kind: "slider",
      key: "dtRatio",
      label: "Explicit Step dt / dt_cfl",
      min: 0.2,
      max: 1.6,
      step: 0.05,
      unit: "x",
      visibleWhen: (p) => String(p.mode ?? "continuum") === "contact"
    },
    {
      kind: "toggle",
      key: "showGhost",
      label: "Show Plastic Dent F_p",
      onLabel: "Shown",
      offLabel: "Hidden",
      visibleWhen: (p) => String(p.mode ?? "continuum") === "continuum"
    }
  ],
  presets: [
    {
      id: "pure-rotation",
      label: "Pure Rotation (45 deg)",
      description: "||E|| = 0.000 exactly while linearized ||eps_lin|| falsely explodes.",
      params: { mode: "continuum", sigmaY: 48, dtRatio: 0.6 }
    },
    {
      id: "plastic-dent",
      label: "Plastic Yield Dent",
      description: "Large shear + stretch exceeding sigma_y leaves permanent F_p.",
      params: { mode: "continuum", sigmaY: 35, dtRatio: 0.65, showGhost: true }
    },
    {
      id: "contact-slip",
      label: "Signorini Stick -> Slip",
      description: "Push laterally outside the Coulomb cone |lam_t| <= mu * lam_n.",
      params: { mode: "contact", mu: 0.4, dtRatio: 0.7 }
    },
    {
      id: "cfl-blowup",
      label: "CFL Limit Exceeded",
      description: "Explicit step dt > dx / c_wave triggers high-frequency instability.",
      params: { mode: "contact", mu: 0.45, dtRatio: 1.35 }
    }
  ],
  initSim: (params) => {
    const sim: Lab31Sim = {
      stretchX: 0,
      stretchY: 0,
      shear: 0,
      angleRad: 0.08,
      Fp: mat2Identity(),
      hysteresis: [{ strain: 0, stress: 0, yielded: false }],
      weightN: 100,
      appliedFx: 28,
      appliedFy: -20,
      slipOffset: 0,
      waveBar: initExplicitWaveBar(),
      lastDtRatio: Number(params.dtRatio ?? 0.65),
      lastShowSecondary: true
    };
    lab31ElastoplasticContact.resetSim!(sim, params);
    return sim;
  },
  resetSim: (sim, params) => {
    const isPureRotPreset =
      params.mode === "continuum" &&
      Number(params.sigmaY) === 48 &&
      Number(params.dtRatio) === 0.6;
    const isStep1PureRotStart =
      params.mode === "continuum" &&
      Number(params.sigmaY) === 48 &&
      Number(params.dtRatio) === 0.65 &&
      params.showGhost === false;
    const isStep2ElasticStart =
      params.mode === "continuum" && Number(params.sigmaY) === 40;
    const isPlasticPreset =
      params.mode === "continuum" && Number(params.sigmaY) === 35;

    if (isPureRotPreset) {
      sim.stretchX = 0;
      sim.stretchY = 0;
      sim.shear = 0;
      sim.angleRad = Math.PI / 4;
      sim.Fp = mat2Identity();
      sim.hysteresis = [{ strain: 0, stress: 0, yielded: false }];
    } else if (isStep1PureRotStart) {
      sim.stretchX = 0;
      sim.stretchY = 0;
      sim.shear = 0;
      sim.angleRad = 0.08;
      sim.Fp = mat2Identity();
      sim.hysteresis = [{ strain: 0, stress: 0, yielded: false }];
    } else if (isStep2ElasticStart) {
      sim.stretchX = 0.06;
      sim.stretchY = -0.02;
      sim.shear = 0.04;
      sim.angleRad = 0.08;
      sim.Fp = mat2Identity();
      const c = evalCurrentContinuum(sim, params);
      sim.hysteresis = [
        { strain: 0, stress: 0, yielded: false },
        { strain: c.logAxialStrain, stress: c.axialStress, yielded: c.yielded }
      ];
    } else if (isPlasticPreset) {
      sim.stretchX = 0.34;
      sim.stretchY = -0.08;
      sim.shear = 0.24;
      sim.angleRad = 0.12;
      const c = evalCurrentContinuum(sim, params);
      sim.Fp = c.Fp;
      sim.hysteresis = [
        { strain: 0, stress: 0, yielded: false },
        { strain: c.logAxialStrain, stress: c.axialStress, yielded: c.yielded }
      ];
    } else {
      sim.stretchX = 0.16;
      sim.stretchY = -0.05;
      sim.shear = 0.12;
      sim.angleRad = 0.22;
      sim.Fp = mat2Identity();
      sim.hysteresis = [{ strain: 0, stress: 0, yielded: false }];
    }

    if (Number(params.mu) === 0.4) {
      sim.appliedFx = 72;
      sim.appliedFy = -15;
    } else {
      sim.appliedFx = 28;
      sim.appliedFy = -20;
    }
    sim.slipOffset = 0;
    sim.waveBar = initExplicitWaveBar();
    sim.lastDtRatio = Number(params.dtRatio ?? 0.65);
  },
  stepSim: (sim, dt, params) => {
    if (dt <= 0) return;
    const c = evalCurrentContact(sim, params);
    if (c.regime === "SLIP") {
      sim.slipOffset = (sim.slipOffset + Math.sign(c.netHorizontalN) * dt * 75) % 48;
    }
    const dtRatio = Number(params.dtRatio ?? 0.65);
    // Reset bounded wave bar if user reduces dtRatio back into CFL-stable regime after divergence
    if (dtRatio <= 1.0 && (sim.lastDtRatio > 1.0 || sim.waveBar.amplitudeM > 1e-3)) {
      sim.waveBar = initExplicitWaveBar();
    }
    sim.lastDtRatio = dtRatio;
    sim.waveBar = stepExplicitWaveBar(sim.waveBar, dtRatio, 2, 210000, 7850, 0.005, c.lambdaN);
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "continuum");
    const cfl = computeExplicitCfl(210000, 7850, 0.005, 9.67e-7 * Number(params.dtRatio ?? 0.65));

    if (mode === "contact") {
      const s = evalCurrentContact(sim, params);
      const regTone =
        s.regime === "LIFT_OFF" ? "blue" : s.regime === "STICK" ? "green" : "orange";
      return [
        { label: "Regime", value: s.regime, tone: regTone },
        { label: "Gap g", value: (s.gap * 1000).toFixed(1), unit: "mm", tone: "blue" },
        { label: "Normal lam_n", value: s.lambdaN.toFixed(1), unit: "N", tone: "ink" },
        { label: "g * lam_n", value: s.complementarity.toFixed(3), tone: "green" },
        {
          label: "CFL Ratio",
          value: `${Number(params.dtRatio ?? 0.65).toFixed(2)}x`,
          tone: cfl.stable ? "green" : "red"
        }
      ];
    }

    const c = evalCurrentContinuum(sim, params);
    return [
      {
        label: "||E|| Green-Lagrange",
        value: c.normE.toFixed(3),
        tone: c.normE < 1e-4 ? "green" : "blue"
      },
      {
        label: "||eps_lin|| Linear",
        value: c.normEpsLin.toFixed(3),
        tone: c.normEpsLin > 0.08 && c.normE < 1e-4 ? "red" : "ink"
      },
      { label: "J = det(F)", value: c.J.toFixed(3), tone: "purple" },
      {
        label: "von Mises",
        value: c.vonMises.toFixed(1),
        unit: "MPa",
        tone: c.yielded ? "orange" : "ink"
      },
      {
        label: "Plastic ||E_p||",
        value: c.plasticStrainEq.toFixed(3),
        tone: c.plasticStrainEq > 0.005 ? "orange" : "green"
      }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "continuum");
    if (mode === "contact") {
      const g = getContactGeometry(safe);
      const s = evalCurrentContact(state.sim, state.params);
      const liftPx = Math.min(48, s.gap * 170);
      const blockCy = g.groundY - g.blockH * 0.5 - liftPx;
      const tipX = clamp(
        g.centerX + state.sim.appliedFx * g.forceScale,
        g.ax + 24,
        g.ax + g.aw - 24
      );
      const tipY = clamp(
        blockCy - state.sim.appliedFy * g.forceScale,
        g.ay + 42,
        g.groundY - 12
      );
      return [
        {
          id: "force_tip",
          x: tipX,
          y: tipY,
          radius: 9,
          label: `F=(${state.sim.appliedFx.toFixed(0)}, ${state.sim.appliedFy.toFixed(0)}) N`
        }
      ];
    }

    const showSecondary = hasLayer(state, "yieldEllipse") || hasLayer(state, "cfl");
    state.sim.lastShowSecondary = showSecondary;
    const g = getPatchGeometry(safe, showSecondary);
    const F = buildDeformationGradient({
      stretchX: state.sim.stretchX,
      stretchY: state.sim.stretchY,
      shear: state.sim.shear,
      angleRad: state.sim.angleRad
    });
    const [dx, dy] = mat2Vec(F, g.halfSize, -g.halfSize);
    const cornerX = clamp(g.patchCenter.x + dx, g.ax + 20, g.ax + g.leftW - 20);
    const cornerY = clamp(g.patchCenter.y + dy, g.ay + 44, g.ay + g.ah - 20);

    const rotX = clamp(
      g.patchCenter.x + Math.cos(state.sim.angleRad - Math.PI * 0.5) * g.rotRadius,
      g.ax + 20,
      g.ax + g.leftW - 20
    );
    const rotY = clamp(
      g.patchCenter.y + Math.sin(state.sim.angleRad - Math.PI * 0.5) * g.rotRadius,
      g.ay + 44,
      g.ay + g.ah - 20
    );

    const allHandles: DragHandle[] = [
      { id: "deform", x: cornerX, y: cornerY, radius: 8.5, label: "Drag Corner (F)" },
      { id: "rotate", x: rotX, y: rotY, radius: 8.5, label: "Rotate theta" }
    ];
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const mode = String(ctx.params.mode ?? "continuum");
    if (mode === "contact" && handleId === "force_tip") {
      const g = getContactGeometry(ctx.safe);
      const s = evalCurrentContact(sim, ctx.params);
      const liftPx = Math.min(48, s.gap * 170);
      const blockCy = g.groundY - g.blockH * 0.5 - liftPx;
      sim.appliedFx = clamp((ctx.x - g.centerX) / g.forceScale, -160, 160);
      sim.appliedFy = clamp((blockCy - ctx.y) / g.forceScale, -110, 165);
      return;
    }

    const g = getPatchGeometry(ctx.safe, sim.lastShowSecondary);
    if (handleId === "rotate") {
      const ang = Math.atan2(ctx.y - g.patchCenter.y, ctx.x - g.patchCenter.x) + Math.PI * 0.5;
      sim.angleRad = ang;
      const c = evalCurrentContinuum(sim, ctx.params);
      recordHysteresis(sim, c);
      return;
    }

    if (handleId === "deform") {
      // Map world pointer offset back into rotated local frame
      const vx = (ctx.x - g.patchCenter.x) / g.halfSize;
      const vy = (ctx.y - g.patchCenter.y) / g.halfSize;
      const cA = Math.cos(-sim.angleRad);
      const sA = Math.sin(-sim.angleRad);
      const lx = cA * vx - sA * vy;
      const ly = sA * vx + cA * vy;

      // Reference top-right corner is (+1, -1)
      sim.stretchX = clamp(lx - 1, -0.45, 0.72);
      sim.stretchY = clamp(-ly - 1, -0.42, 0.58);
      sim.shear = clamp((lx - (1 + sim.stretchX)) * 0.7 + (ly + (1 + sim.stretchY)) * 0.55, -0.55, 0.55);

      // Update plastic flow F_p via radial return mapping
      const cState = evalCurrentContinuum(sim, ctx.params);
      if (cState.yielded) {
        sim.Fp = cState.Fp;
      }
      recordHysteresis(sim, cState);
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "continuum");
    const dtRatio = Number(state.params.dtRatio ?? 0.65);
    const cfl = computeExplicitCfl(210000, 7850, 0.005, 9.67e-7 * dtRatio);

    if (mode === "contact") {
      const g = getContactGeometry(safe);
      const s = evalCurrentContact(state.sim, state.params);
      const mu = Number(state.params.mu ?? 0.45);
      const showCfl = hasLayer(state, "cfl");
      const bar = state.sim.waveBar;
      // Display-clamped wave bar displacement (only display is clamped so canvas never NaNs;
      // numerical amplitude is reported verbatim in the CFL card & Inspector!)
      const uMid = bar.uCurr[1];
      const dispScalePx = 120000;
      const waveShakeX = showCfl ? clamp(uMid * dispScalePx, -14, 14) : 0;
      const waveLiftPx = showCfl ? clamp(Math.abs(bar.uCurr[0] - bar.uCurr[2]) * dispScalePx * 0.35, 0, 8) : 0;

      const inner = drawPanelFrame(
        ctx,
        g.ax,
        g.ay,
        g.aw,
        g.ah,
        "Signorini-Coulomb Contact & Friction Cone",
        `mu = ${mu.toFixed(2)} · W = ${state.sim.weightN.toFixed(0)} N`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(inner.x, inner.y, inner.w, inner.h);
      ctx.clip();

      // Rigid steel plane + sliding tick marks
      ctx.fillStyle = "#f1f5f9";
      ctx.fillRect(inner.x, g.groundY, inner.w, inner.y + inner.h - g.groundY);
      ctx.beginPath();
      ctx.moveTo(inner.x, g.groundY);
      ctx.lineTo(inner.x + inner.w, g.groundY);
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1.2;
      const offset = ((state.sim.slipOffset % 24) + 24) % 24;
      for (let hx = inner.x - 24 + offset; hx < inner.x + inner.w + 24; hx += 24) {
        ctx.beginPath();
        ctx.moveTo(hx, g.groundY);
        ctx.lineTo(hx - 12, g.groundY + 14);
        ctx.stroke();
      }

      // Block position driven by Signorini gap & 3-node wave bar
      const liftPx = Math.min(48, s.gap * 170) + (s.regime === "LIFT_OFF" ? 0 : waveLiftPx);
      const bx = g.centerX - g.blockW * 0.5 + waveShakeX;
      const by = g.groundY - g.blockH - liftPx;
      const blockCy = by + g.blockH * 0.5;

      // Friction cone drawn directly under contact patch when in contact
      if (s.lambdaN > 0) {
        const coneH = clamp(s.lambdaN * 0.65, 36, 95);
        const coneHalfW = coneH * mu;
        ctx.beginPath();
        ctx.moveTo(g.centerX, g.groundY);
        ctx.lineTo(g.centerX - coneHalfW, g.groundY + coneH);
        ctx.lineTo(g.centerX + coneHalfW, g.groundY + coneH);
        ctx.closePath();
        ctx.fillStyle = s.regime === "SLIP" ? "rgba(235,104,52,0.16)" : "rgba(27,175,122,0.14)";
        ctx.fill();
        ctx.strokeStyle = s.regime === "SLIP" ? PALETTE.orange : PALETTE.green;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Reaction force vector inside cone (pointing down into cone for clarity of |lam_t| <= mu lam_n)
        const rTipX = g.centerX - s.lambdaT * (coneH / Math.max(1, s.lambdaN));
        const rTipY = g.groundY + coneH;
        drawArrow(ctx, g.centerX, g.groundY, rTipX, rTipY, {
          color: s.regime === "SLIP" ? PALETTE.orange : PALETTE.green,
          lineWidth: 2.3
        });

        drawPillLabel(
          ctx,
          `Friction Cone |lam_t| <= ${(mu * s.lambdaN).toFixed(0)} N`,
          g.centerX,
          Math.min(inner.y + inner.h - 14, g.groundY + coneH + 14),
          {
            color: s.regime === "SLIP" ? PALETTE.orange : PALETTE.green,
            border: s.regime === "SLIP" ? PALETTE.orange : PALETTE.green
          }
        );
      } else {
        // Gap dimension callout in LIFT_OFF
        drawDashedLeader(ctx, g.centerX, g.groundY, g.centerX, by + g.blockH, PALETTE.blue);
        drawPillLabel(
          ctx,
          `Gap g = ${(s.gap * 1000).toFixed(1)} mm (lam_n = 0)`,
          g.centerX,
          (g.groundY + by + g.blockH) * 0.5,
          { color: PALETTE.blue, border: PALETTE.blue }
        );
      }

      // Draw rigid/elastic block
      const regColor =
        s.regime === "LIFT_OFF"
          ? PALETTE.blue
          : s.regime === "STICK"
          ? PALETTE.green
          : PALETTE.orange;

      drawRoundedBox(ctx, bx, by, g.blockW, g.blockH, 8, {
        fill: "#ffffff",
        stroke: regColor,
        lineWidth: 2.2,
        shadow: true
      });
      drawPillLabel(ctx, s.regime, g.centerX, blockCy, {
        color: regColor,
        border: `${regColor}66`,
        bg: `${regColor}12`
      });

      // Applied force arrow from block center to drag handle
      const tipX = clamp(
        g.centerX + state.sim.appliedFx * g.forceScale,
        g.ax + 24,
        g.ax + g.aw - 24
      );
      const tipY = clamp(
        blockCy - state.sim.appliedFy * g.forceScale,
        g.ay + 42,
        g.groundY - 12
      );
      drawArrow(ctx, g.centerX, blockCy, tipX, tipY, {
        color: PALETTE.ink,
        lineWidth: 2.2
      });

      // Top-left regime & complementarity badge
      drawRoundedBox(ctx, inner.x + 8, inner.y + 8, 224, 54, 10, {
        fill: "rgba(255,255,255,0.94)",
        stroke: PALETTE.line
      });
      drawBadge(ctx, `Regime: ${s.regime}`, inner.x + 76, inner.y + 24, regColor);
      drawPillLabel(
        ctx,
        `g*lam_n = ${s.complementarity.toFixed(3)} · lam_t = ${s.lambdaT.toFixed(0)} N`,
        inner.x + 120,
        inner.y + 46,
        { color: PALETTE.sub, border: PALETTE.line }
      );

      // Top-right explicit CFL warning bar + 3-node wave bar visualizer
      if (showCfl) {
        const cflW = Math.min(244, inner.w * 0.44);
        const cflX = inner.x + inner.w - cflW - 8;
        drawRoundedBox(ctx, cflX, inner.y + 8, cflW, 80, 10, {
          fill: cfl.stable ? "rgba(255,255,255,0.94)" : "rgba(227,73,72,0.08)",
          stroke: cfl.stable ? PALETTE.line : PALETTE.red
        });
        drawPillLabel(
          ctx,
          cfl.stable ? `CFL Stable (${dtRatio.toFixed(2)}x)` : `CFL VIOLATED (${dtRatio.toFixed(2)}x)!`,
          cflX + cflW * 0.5,
          inner.y + 23,
          {
            color: cfl.stable ? PALETTE.green : PALETTE.red,
            border: cfl.stable ? PALETTE.green : PALETTE.red
          }
        );
        // Draw 3-node explicit central-difference elastic wave bar nodes u0, u1, u2
        const barY = inner.y + 49;
        const nodeXs = [cflX + 26, cflX + cflW * 0.5, cflX + cflW - 26];
        const nodePts = bar.uCurr.map((u, idx) => [
          clamp(nodeXs[idx] + clamp(u * 120000, -14, 14), cflX + 10, cflX + cflW - 10),
          barY + clamp(u * 80000, -6, 6)
        ]);
        ctx.beginPath();
        ctx.moveTo(nodePts[0][0], nodePts[0][1]);
        ctx.lineTo(nodePts[1][0], nodePts[1][1]);
        ctx.lineTo(nodePts[2][0], nodePts[2][1]);
        ctx.strokeStyle = cfl.stable ? PALETTE.blue : PALETTE.red;
        ctx.lineWidth = 2;
        ctx.stroke();
        for (const [nx, ny] of nodePts) {
          ctx.beginPath();
          ctx.arc(nx, ny, 3.8, 0, Math.PI * 2);
          ctx.fillStyle = cfl.stable ? PALETTE.blue : PALETTE.red;
          ctx.fill();
        }
        drawPillLabel(
          ctx,
          `||u||_inf = ${formatWaveAmp(bar.amplitudeM)} (c=${cfl.cWave.toFixed(0)}m/s)`,
          cflX + cflW * 0.5,
          inner.y + 73,
          { color: cfl.stable ? PALETTE.sub : PALETTE.red, border: cfl.stable ? PALETTE.line : PALETTE.red }
        );
      }

      ctx.restore();

      const handles = lab31ElastoplasticContact.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: PALETTE.ink
        });
      }
      return;
    }

    // CONTINUUM MODE
    const showYield = hasLayer(state, "yieldEllipse");
    const showCfl = hasLayer(state, "cfl");
    const showSecondary = showYield || showCfl;
    state.sim.lastShowSecondary = showSecondary;
    const g = getPatchGeometry(safe, showSecondary);
    const cState = evalCurrentContinuum(state.sim, state.params);
    const sigmaY = Number(state.params.sigmaY ?? 48);
    const showGhost = Boolean(state.params.showGhost ?? true);

    const leftInner = drawPanelFrame(
      ctx,
      g.ax,
      g.ay,
      g.leftW,
      g.ah,
      "2D Material Patch: F = dx/dX = F_e F_p",
      `J = ${cState.J.toFixed(2)} · sigma_vm = ${cState.vonMises.toFixed(1)} MPa`,
      PALETTE.orange
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
    ctx.clip();

    // Reference undeformed outline
    ctx.save();
    ctx.strokeStyle = PALETTE.mute;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.strokeRect(
      g.patchCenter.x - g.halfSize,
      g.patchCenter.y - g.halfSize,
      g.halfSize * 2,
      g.halfSize * 2
    );
    ctx.restore();

    // Ghost permanent plastic dent outline F_p
    if (showGhost && cState.plasticStrainEq > 0.002) {
      const pCorners = [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1]
      ].map(([ux, uy]) => {
        const [px, py] = mat2Vec(state.sim.Fp, ux * g.halfSize, uy * g.halfSize);
        return [g.patchCenter.x + px, g.patchCenter.y + py];
      });
      ctx.save();
      ctx.beginPath();
      pCorners.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.closePath();
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.restore();
    }

    // Deformed 4x4 finite element patch
    const F = cState.F;
    const toWorld = (ux: number, uy: number): [number, number] => {
      const [wx, wy] = mat2Vec(F, ux * g.halfSize, uy * g.halfSize);
      return [g.patchCenter.x + wx, g.patchCenter.y + wy];
    };

    const corners = [
      toWorld(-1, -1),
      toWorld(1, -1),
      toWorld(1, 1),
      toWorld(-1, 1)
    ];

    const yFrac = clamp(cState.yieldRatio, 0, 1);
    ctx.beginPath();
    corners.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = cState.yielded
      ? "rgba(235, 104, 52, 0.22)"
      : `rgba(42, 120, 214, ${(0.08 + 0.16 * yFrac).toFixed(2)})`;
    ctx.fill();
    ctx.strokeStyle = cState.yielded ? PALETTE.orange : PALETTE.blue;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Internal 4x4 mesh lines
    ctx.strokeStyle = cState.yielded ? "rgba(235,104,52,0.45)" : "rgba(42,120,214,0.35)";
    ctx.lineWidth = 1;
    for (let k = -1; k <= 1; k += 0.5) {
      const [x1, y1] = toWorld(k, -1);
      const [x2, y2] = toWorld(k, 1);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      const [hx1, hy1] = toWorld(-1, k);
      const [hx2, hy2] = toWorld(1, k);
      ctx.beginPath();
      ctx.moveTo(hx1, hy1);
      ctx.lineTo(hx2, hy2);
      ctx.stroke();
    }

    // Orbit arc for rotation handle
    ctx.beginPath();
    ctx.arc(g.patchCenter.x, g.patchCenter.y, g.rotRadius, -Math.PI, Math.PI);
    ctx.strokeStyle = "rgba(98, 80, 214, 0.22)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // Strain invariance side-by-side comparison badge card (top-left inside left panel)
    const cardW = Math.min(leftInner.w - 16, 360);
    drawRoundedBox(ctx, leftInner.x + 8, leftInner.y + 6, cardW, 52, 10, {
      fill: "rgba(255,255,255,0.95)",
      stroke: PALETTE.line
    });
    const pureRotLike = cState.normE < 1e-4 && cState.normEpsLin > 0.05;
    drawPillLabel(
      ctx,
      `||E|| = ${cState.normE.toFixed(3)} ${cState.normE < 1e-4 ? "(INVARIANT)" : ""}`,
      leftInner.x + 16,
      leftInner.y + 22,
      {
        align: "left",
        color: cState.normE < 1e-4 ? PALETTE.green : PALETTE.blue,
        border: cState.normE < 1e-4 ? PALETTE.green : PALETTE.blue
      }
    );
    drawPillLabel(
      ctx,
      `||eps_lin|| = ${cState.normEpsLin.toFixed(3)} ${pureRotLike ? "(FALSE!)" : ""}`,
      leftInner.x + cardW,
      leftInner.y + 22,
      {
        align: "right",
        color: pureRotLike ? PALETTE.red : PALETTE.sub,
        border: pureRotLike ? PALETTE.red : PALETTE.line
      }
    );
    drawPillLabel(
      ctx,
      `Psi(F_e) = ${cState.psi.toFixed(2)} MPa · Plastic ||E_p|| = ${cState.plasticStrainEq.toFixed(3)}`,
      leftInner.x + 16,
      leftInner.y + 44,
      { align: "left", color: PALETTE.sub, border: PALETTE.line }
    );

    ctx.restore();

    // Right/bottom panel: von Mises Yield Ellipse in (sigma1, sigma2) + CFL Bar
    if (g.twoCol || g.stacked) {
      const panelY = g.rightY;
      const panelH = g.rightH;
      const topH = showCfl && showYield ? Math.round(panelH * (g.stacked ? 0.62 : 0.68)) : panelH;
      const botY = showYield ? panelY + topH + 8 : panelY;
      const botH = showYield ? Math.max(44, panelH - topH - 8) : panelH;

      if (showYield) {
        const vmInner = drawPanelFrame(
          ctx,
          g.rightX,
          panelY,
          g.rightW,
          topH,
          "von Mises Yield Ellipse",
          "(sigma_1, sigma_2) space",
          PALETTE.purple
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(vmInner.x, vmInner.y, vmInner.w, vmInner.h);
        ctx.clip();

        const scale = clamp((Math.min(vmInner.w, vmInner.h) * 0.34) / Math.max(20, sigmaY), 0.4, 2.2);
        // Axes
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(vmInner.x + 10, vmInner.cy);
        ctx.lineTo(vmInner.x + vmInner.w - 10, vmInner.cy);
        ctx.moveTo(vmInner.cx, vmInner.y + 10);
        ctx.lineTo(vmInner.cx, vmInner.y + vmInner.h - 10);
        ctx.stroke();

        // Exact von Mises ellipse: s1^2 - s1*s2 + s2^2 = sigmaY^2
        ctx.beginPath();
        const steps = 72;
        for (let i = 0; i <= steps; i++) {
          const ang = (i / steps) * Math.PI * 2;
          const u = Math.cos(ang);
          const v = Math.sin(ang);
          const r = sigmaY / Math.sqrt(Math.max(1e-6, u * u - u * v + v * v));
          const px = vmInner.cx + r * u * scale;
          const py = vmInner.cy - r * v * scale;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(98, 80, 214, 0.08)";
        ctx.fill();
        ctx.strokeStyle = PALETTE.purple;
        ctx.lineWidth = 1.8;
        ctx.stroke();

        // Stress dot
        const [s1, s2] = cState.principalStress;
        const dotX = clamp(vmInner.cx + s1 * scale, vmInner.x + 12, vmInner.x + vmInner.w - 12);
        const dotY = clamp(vmInner.cy - s2 * scale, vmInner.y + 12, vmInner.y + vmInner.h - 12);
        ctx.beginPath();
        ctx.arc(dotX, dotY, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = cState.yielded ? PALETTE.orange : PALETTE.blue;
        ctx.fill();
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        drawPillLabel(
          ctx,
          cState.yielded ? "YIELDED (Radial Return)" : "ELASTIC INTERIOR",
          vmInner.cx,
          vmInner.y + vmInner.h - 12,
          {
            color: cState.yielded ? PALETTE.orange : PALETTE.blue,
            border: cState.yielded ? PALETTE.orange : PALETTE.blue
          }
        );
        ctx.restore();
      }

      // Bottom right panel: Explicit CFL Acoustic Wave Limit
      if (showCfl) {
        const cflInner = drawPanelFrame(
          ctx,
          g.rightX,
          botY,
          g.rightW,
          botH,
          "Explicit CFL Wave Limit",
          `dt / dt_cfl = ${dtRatio.toFixed(2)}x`,
          cfl.stable ? PALETTE.green : PALETTE.red
        );
        const barW = cflInner.w - 16;
        const barX = cflInner.x + 8;
        const barY = cflInner.cy - 6;
        drawRoundedBox(ctx, barX, barY, barW, 12, 6, { fill: PALETTE.soft, stroke: PALETTE.line });
        const fillFrac = clamp(dtRatio / 1.6, 0, 1);
        drawRoundedBox(ctx, barX, barY, barW * fillFrac, 12, 6, {
          fill: cfl.stable ? PALETTE.green : PALETTE.red
        });
        // Critical 1.0x marker
        const critX = barX + barW * (1.0 / 1.6);
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(critX, barY - 4);
        ctx.lineTo(critX, barY + 16);
        ctx.stroke();

        drawPillLabel(
          ctx,
          cfl.stable
            ? `STABLE: dt_cfl = ${(cfl.dtCfl * 1e6).toFixed(2)} us`
            : `BLOW-UP: dt > dx / c_wave!`,
          cflInner.cx,
          cflInner.y + cflInner.h - 12,
          {
            color: cfl.stable ? PALETTE.green : PALETTE.red,
            border: cfl.stable ? PALETTE.green : PALETTE.red
          }
        );
      }
    }

    // Draw interactive handles on top
    const handles = lab31ElastoplasticContact.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent: hd.id === "rotate" ? PALETTE.purple : PALETTE.orange
      });
    }
  },
  Inspector: Lab31Inspector,
  steps: [
    {
      id: "finite-strain",
      title: "Finite Strain F & Rotational Invariance",
      body: "We begin this mechanics arc by separating true stretch from pure rigid rotation. Spinning a real steel block in empty space creates **zero physical stretch or stress**. Green-Lagrange finite strain `E` cancels rotations identically, whereas nonzero `||eps_lin||` is a **small-angle math approximation artifact** that makes naive linear-FEA parts inflate artificially when turned. Spin the blue grid inside its dashed gray rest outline and compare both readouts.",
      tryPrompt:
        "Drag **Rotate theta** past 45 degrees without stretching and compare the Green-Lagrange norm vs linearized strain.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 48,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: false
      },
      visibleControls: ["sigmaY"],
      visibleLayers: ["patch"],
      focusHandles: ["rotate"],
      hudIndices: [0, 1, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Rotate the block to at least 45 deg while keeping Green-Lagrange ||E|| < 0.04",
        check: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          return Math.abs(sim.angleRad) >= Math.PI / 4 - 0.04 && c.normE < 0.04;
        },
        progressText: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          const deg = Math.abs((sim.angleRad * 180) / Math.PI);
          return `theta = ${deg.toFixed(0)} deg / 45 deg · ||E|| = ${c.normE.toFixed(3)} · ||eps_lin|| = ${c.normEpsLin.toFixed(3)}`;
        },
        insight:
          "Because F = R satisfies R^T R = I, finite Green-Lagrange strain E stays zero under any rigid rotation."
      },
      takeaway:
        "Green-Lagrange finite strain E cancels rigid rotations identically, whereas linearized strain invents fake compression.",
      whyExplanation:
        "Spinning the block without stretching proved that real strain depends only on relative distances between material fibers, never on overall orientation. Frame-invariant finite strain prevents finite-element and structural solvers from inventing phantom stresses whenever a machine part or frame rotates freely in 3D.",
      camera: { scale: 1.12, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Finite vs Linearized Strain",
        formula:
          "E = \\tfrac{1}{2}(F^T F - I) = \\tfrac{1}{2}(U^2 - I), \\qquad \\varepsilon_{\\text{lin}} = \\tfrac{1}{2}(F + F^T) - I",
        note: "Under pure rigid rotation $F = R(\\theta)$, $R^T R = I$ makes $E = 0$, whereas $\\|\\varepsilon_{\\text{lin}}\\|_F = \\sqrt{2}(1 - \\cos\\theta)$ grows falsely [@simo1998].",
        citations: ["simo1998"]
      }
    },
    {
      id: "von-mises",
      title: "von Mises Yield & Permanent Denting",
      body: "Now that true stretch is isolated from rotation, we ask when metal stops springing back. Von Mises yield is the distortion limit where ductile steel shifts from reversible elasticity to permanent plastic flow. Drag the corner handle on the grid until the dot exits the purple yield ellipse, turning the patch orange and leaving a purple dashed dent.",
      tryPrompt:
        "Drag **Drag Corner (F)** outward (or lower **sigma_y**) until the patch yields orange and accumulates permanent plastic flow.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 40,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: true
      },
      visibleControls: ["sigmaY", "showGhost"],
      visibleLayers: ["patch", "yieldEllipse"],
      focusHandles: ["deform", "rotate"],
      hudIndices: [3, 4, 2],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Exceed von Mises yield so permanent plastic strain ||E_p|| >= 0.04",
        check: (sim, params) => evalCurrentContinuum(sim, params).plasticStrainEq >= 0.04,
        progressText: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          return `Plastic ||E_p|| = ${c.plasticStrainEq.toFixed(3)} / 0.040 · sigma_vm = ${c.vonMises.toFixed(1)} MPa`;
        },
        insight:
          "Radial return projects trial stress back onto the von Mises surface and updates F_p, locking in a permanent dent."
      },
      takeaway:
        "Multiplicative elastoplasticity F = F_e F_p records permanent yielding via J2 radial return whenever stress hits the yield surface.",
      whyExplanation:
        "Pushing the stress state outside the yield ellipse permanently shifted the stress-free reference shape, proving that plastic deformation depends on load history rather than current stretch alone. Nonlinear structural solvers track this plastic state F_p so unloading leaves realistic permanent dents instead of snapping back like rubber.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Multiplicative J2 Return Mapping",
        formula:
          "F = F_e F_p, \\qquad f(\\boldsymbol{\\sigma}) = \\sqrt{\\tfrac{3}{2}}\\|\\mathbf{s}\\|_F - \\sigma_y \\le 0",
        note: "When trial deviatoric stress exceeds $\\sigma_y$, radial return scales $\\mathbf{s}$ back onto the yield cylinder while keeping plastic flow isochoric ($\\det F_p = 1$) [@simo1998].",
        citations: ["simo1998"]
      }
    },
    {
      id: "signorini-coulomb",
      title: "Signorini Non-Penetration & Friction Cone",
      bridgePages: [
        {
          id: "bridge-yield-to-contact",
          kicker: "Concept Bridge",
          title: "From Internal Metal Yielding to Boundary Surface Contact",
          body: "Steps 1 and 2 tracked stress inside a single continuous block (Green-Lagrange strain E and von Mises plastic yield F = F_e F_p). Real parts also bump into floors, presses, and barriers where forces switch sharply between open air, static stick, and sliding slip. Signorini complementarity enforces non-negative gap g >= 0 and non-adhesive normal force λ_n >= 0 (with g · λ_n = 0), while Coulomb friction traps sideways reaction |λ_t| <= μ · λ_n inside the shaded wedge beneath the block.",
          callout: "When sideways push exceeds μ · λ_n, the reaction arrow pins to the cone edge and the block accelerates sideways.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
          visibleLayers: ["contact"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
        }
      ],
      body: "Moving from internal stress to surface interfaces, we now test how solids push and grip without overlapping. Signorini-Coulomb contact forbids interpenetration or tension while capping sideways friction at `μ · λ_n`. Drag the black force arrow on the block until the reaction hits the shaded friction cone wall and turns orange to slip.",
      tryPrompt:
        "Drag the **Force Tip** sideways (or lower **mu**) to break static stick and push the reaction onto the Coulomb cone boundary.",
      presetPatch: {
        mode: "contact",
        sigmaY: 48,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: true
      },
      visibleControls: ["mu"],
      visibleLayers: ["contact"],
      focusHandles: ["force_tip"],
      hudIndices: [0, 1, 2, 3],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Push tangential force past mu * lambda_n to trigger SLIP",
        check: (sim, params) => evalCurrentContact(sim, params).regime === "SLIP",
        progressText: (sim, params) => {
          const s = evalCurrentContact(sim, params);
          return `Regime: ${s.regime} · Cone use ${(s.coneRatio * 100).toFixed(0)}%`;
        },
        insight:
          "Once |F_x| exceeds mu * lambda_n, tangential force saturates on the cone boundary and the block accelerates sideways."
      },
      takeaway:
        "Hard contact pairs unilateral non-penetration complementarity with a Coulomb friction cone bounding tangential grip.",
      whyExplanation:
        "Pushing laterally past the friction cone edge forced the contact reaction to saturate and the block to slide, demonstrating how contact switches sharply between stick, slip, and lift-off. Because those regime switches are nonsmooth, structural and multibody contact solvers must handle active-set complementarity carefully.",
      camera: { scale: 1.14, nx: 0.48, ny: 0.58 },
      formalization: {
        label: "Formalize Signorini-Coulomb Complementarity",
        formula:
          "0 \\le g \\perp \\lambda_n \\ge 0, \\qquad |\\lambda_t| \\le \\mu\\,\\lambda_n",
        note: "Complementarity $g\\cdot\\lambda_n = 0$ forbids both overlap and adhesive tension, while Coulomb friction switches sharply between STICK and SLIP [@acary2008].",
        citations: ["acary2008"]
      }
    },
    {
      id: "cfl-vs-implicit",
      title: "Explicit CFL Limit vs Implicit Stepping",
      bridgePages: [
        {
          id: "bridge-contact-to-cfl",
          kicker: "Concept Bridge",
          title: "Why Sound Waves Dictate Your Solver Timestep",
          body: "Contact laws tell you the forces at a single instant, but advancing a whole mesh forward in time creates a strict speed limit. An explicit integrator updates each node strictly from its immediate neighbors' previous state. Therefore a stress wave traveling at acoustic speed c_wave = sqrt(E / ρ) cannot jump past one mesh element Δx in a single timestep Δt. Crossing Δt / Δt_cfl > 1.0 causes numerical energy to explode exponentially, which is why explicit steel crash codes need sub-microsecond steps whereas implicit Newton/LCP solvers solve coupled equations to stay stable.",
          callout: "Stiff steel (high E, modest ρ) sends elastic waves at ~5,170 m/s, shrinking explicit Δt_cfl below 1 microsecond on 5 mm meshes.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.5, dtRatio: 0.85, showGhost: true },
          visibleLayers: ["contact", "cfl"],
          focusHandles: [],
          hudIndices: [4, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Contact laws give instantaneous forces, yet advancing a stiff mesh in time hits a strict stability ceiling. The Courant-Friedrichs-Lewy (CFL) limit requires each explicit timestep to stay shorter than the acoustic wave transit time across one element (`Δt_cfl = Δx / sqrt(E/ρ)`). Slide the step ratio past `1.00x` and watch the three-node bar in the top-right card turn red and explode.",
      tryPrompt:
        "Slide **Explicit Step dt / dt_cfl** above 1.00x to watch the 3-node bar blow up, then answer the Concept Check.",
      presetPatch: {
        mode: "contact",
        sigmaY: 48,
        mu: 0.5,
        dtRatio: 0.85,
        showGhost: true
      },
      visibleControls: ["dtRatio", "mu"],
      visibleLayers: ["contact", "cfl"],
      focusHandles: ["force_tip"],
      hudIndices: [4, 2, 0],
      usesClock: true,
      autoPlay: true,
      resetSimOnEnter: true,
      goal: {
        prompt: "Push Explicit Step dt / dt_cfl above 1.05x to trigger the 3-node wave bar blow-up",
        check: (sim, params) =>
          Number(params.dtRatio ?? 0.85) > 1.05 && sim.waveBar.amplitudeM > 5e-4,
        progressText: (sim, params) => {
          const r = Number(params.dtRatio ?? 0.85);
          return `dt / dt_cfl = ${r.toFixed(2)}x · ||u||_inf = ${formatWaveAmp(sim.waveBar.amplitudeM)}`;
        },
        insight:
          "When dt exceeds dx / c_wave, central difference amplifies the highest mesh frequency exponentially."
      },
      microCheck: {
        question:
          "Why must explicit structural crash solvers like OpenRadioss step at sub-microsecond timesteps on millimeter steel meshes?",
        options: [
          "Plasticity cannot be evaluated at larger timesteps",
          "Explicit stepping is bounded by the acoustic wave transit time across the smallest element",
          "Signorini complementarity forbids timesteps below one millisecond",
          "Steel density drops to zero above 100 Hz"
        ],
        correctIndex: 1,
        hint: "Check the CFL card formula in the top right: acoustic wave speed c = sqrt(E / rho) sets dt_cfl = dx / c.",
        explanation:
          "In stiff steel (E = 210 GPa), longitudinal waves travel near 5170 m/s, forcing explicit central difference steps below dx / c_wave while implicit Newton/LCP solvers step larger [@todorov2012mujoco; @warp2022]."
      },
      takeaway:
        "Explicit elastodynamics is speed-limited by the acoustic CFL wave transit time across the smallest element, unlike implicit Newton solvers.",
      whyExplanation:
        "Stepping past the acoustic wave transit limit made the three-node bar explode because numerical signals cannot jump farther than one element per explicit step. That speed-of-sound ceiling forces explicit steel crash codes into sub-microsecond steps, motivating implicit Newton solvers that take much larger timesteps safely.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Acoustic CFL Stability Bound",
        formula:
          "c_{\\text{wave}} = \\sqrt{\\frac{E}{\\rho}}, \\qquad \\Delta t \\le \\Delta t_{\\text{CFL}} = \\frac{\\Delta x}{c_{\\text{wave}}}",
        note: "Implicit complementarity engines such as MuJoCo and NVIDIA Warp bypass the acoustic CFL barrier via linear/LCP solves per step [@todorov2012mujoco; @warp2022].",
        citations: ["todorov2012mujoco", "warp2022"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab31-q1",
      kicker: "Concept Check",
      title: "Pure Rotation Under Finite vs Linearized Strain",
      question:
        "When a square block rotates rigidly by 60 degrees with zero stretching (F = R), how do Green-Lagrange finite strain E and linearized strain eps_lin behave?",
      options: [
        "Both E and eps_lin grow equally with angle theta.",
        "E stays identically zero because R^T R = I, while eps_lin falsely predicts compression.",
        "E explodes toward infinity while eps_lin stays zero.",
        "Both become negative because rotation shrinks material volume."
      ],
      correctIndex: 1,
      hint: "Evaluate E = 0.5 * (F^T F - I) when F is an orthogonal rotation matrix R satisfying R^T R = I.",
      explanation:
        "Green-Lagrange strain depends on F^T F, which cancels rigid rotations identically, whereas linearized strain 0.5*(F+F^T)-I ignores quadratic terms and invents phantom compression.",
      presetPatch: { mode: "continuum", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: false },
      visibleLayers: ["patch"],
      camera: { scale: 1.1, nx: 0.48, ny: 0.52 }
    },
    {
      id: "lab31-q2",
      kicker: "Concept Check",
      title: "Multiplicative Elastoplasticity F = F_e F_p",
      question:
        "In ductile metals modeled with F = F_e F_p and von Mises radial return, what happens when a block is unloaded after stress exceeds σ_y?",
      options: [
        "The plastic factor F_p resets to identity automatically upon unloading.",
        "The block expands infinitely because radial return adds energy.",
        "The elastic part F_e relaxes back, leaving a permanent plastic dent recorded in F_p.",
        "The yield limit σ_y permanently drops to zero MPa."
      ],
      correctIndex: 2,
      hint: "Compare the reversible spring component F_e with the history-dependent plastic component F_p.",
      explanation:
        "Once deviatoric stress crosses the von Mises yield cylinder, radial return updates F_p permanently so unloading recovers only F_e and leaves a lasting dent.",
      presetPatch: { mode: "continuum", sigmaY: 36, mu: 0.45, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["patch", "yieldEllipse"],
      camera: { scale: 1.06, nx: 0.54, ny: 0.5 }
    },
    {
      id: "lab31-q3",
      kicker: "Concept Check",
      title: "Signorini Non-Penetration Complementarity",
      question:
        "What physical situation does the Signorini complementarity rule 0 <= g, 0 <= λ_n, and g * λ_n = 0 enforce at a floor interface?",
      options: [
        "Surfaces must always stay glued together with tensile force.",
        "Normal force λ_n grows proportionally to how far the block sinks below the floor.",
        "Friction coefficient μ must equal 1.0 for every contact pair.",
        "No interpenetration (g >= 0), no adhesive pulling (λ_n >= 0), and contact force acts only when the gap is closed (g = 0)."
      ],
      correctIndex: 3,
      hint: "Check the three conditions individually: gap sign, normal force sign, and their product being zero.",
      explanation:
        "If gap g > 0 (airborne), λ_n must be zero; if the floor pushes upward (λ_n > 0), the gap g must be exactly zero.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["contact"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
    },
    {
      id: "lab31-q4",
      kicker: "Concept Check",
      title: "Stick-to-Slip Boundary in the Coulomb Cone",
      question:
        "A block experiences a normal reaction λ_n = 100 N on a floor with friction coefficient μ = 0.40. At what horizontal push magnitude does it break free from static stick and start sliding?",
      options: [
        "Above 40 N, where tangential force hits the Coulomb cone wall |λ_t| = μ · λ_n.",
        "At 250 N, because μ divides normal force instead of multiplying it.",
        "At 0 N, because Signorini contact forbids static grip.",
        "Only above 100 N, independent of surface roughness μ."
      ],
      correctIndex: 0,
      hint: "Plug λ_n = 100 N and μ = 0.40 directly into the friction cone inequality |λ_t| <= μ · λ_n.",
      explanation:
        "Static friction can resist horizontal pushes up to μ · λ_n = 0.40 * 100 = 40 N; beyond that, the reaction pins to the cone edge and the block slips.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.4, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["contact"],
      camera: { scale: 1.14, nx: 0.48, ny: 0.56 }
    },
    {
      id: "lab31-q5",
      kicker: "Concept Check",
      title: "Acoustic CFL Timestep Scaling",
      question:
        "If an engineer halves the smallest finite-element size Δx on a steel mesh while keeping Young's modulus E and density ρ fixed, what happens to the explicit CFL stability limit Δt_cfl?",
      options: [
        "It doubles because smaller elements vibrate more slowly.",
        "It cuts in half because Δt_cfl = Δx / sqrt(E / ρ) scales linearly with Δx.",
        "It stays unchanged because sound speed depends only on total part mass.",
        "It drops by a factor of four because wave speed doubles."
      ],
      correctIndex: 1,
      hint: "Examine how Δx enters Δt_cfl = Δx / c_wave when c_wave = sqrt(E / ρ) stays constant.",
      explanation:
        "Because steel wave speed c_wave stays constant, halving element length Δx cuts wave transit time across a single cell in half, doubling the required explicit step count.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.5, dtRatio: 0.85, showGhost: true },
      visibleLayers: ["contact", "cfl"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-continuum-return",
      title: "Continuum Mechanics & Return Mapping",
      category: "theory",
      markdown:
        "Finite-strain elastoplasticity decomposes $F = F_e F_p$ [@simo1998]. Hyperelastic stress derives from Neo-Hookean energy $\\Psi(F_e)$ on the elastic intermediate configuration, while J2 radial return scales the deviatoric trial stress $\\mathbf{s}^{\\text{trial}}$ back to $\\sqrt{\\frac{3}{2}}\\|\\mathbf{s}\\| = \\sigma_y$ and enforces isochoric plastic flow $\\det(F_p) = 1$.",
      formula:
        "E = \\tfrac{1}{2}(F^T F - I), \\quad F = F_e F_p, \\quad f(\\boldsymbol{\\sigma}) = \\sqrt{\\tfrac{3}{2}}\\|\\mathbf{s}\\|_F - \\sigma_y \\le 0",
      citations: ["simo1998"]
    },
    {
      id: "dd-signorini-lcp",
      title: "Signorini-Coulomb LCP Complementarity",
      category: "theory",
      markdown:
        "Nonsmooth contact couples unilateral normal non-penetration with the Coulomb friction cone [@acary2008]. Because the active contact set switches discretely at $g = 0$ and $|\\lambda_t| = \\mu\\lambda_n$, trajectories are Lipschitz-continuous in time yet non-differentiable at grazing transitions.",
      formula:
        "0 \\le g \\perp \\lambda_n \\ge 0, \\qquad |\\lambda_t| \\le \\mu \\lambda_n, \\qquad \\dot{u}_t (\\mu\\lambda_n - |\\lambda_t|) = 0",
      citations: ["acary2008"]
    },
    {
      id: "dd-explicit-implicit",
      title: "Explicit OpenRadioss vs Implicit Newton / MJWarp",
      category: "systems",
      markdown:
        "In steel ($E \\approx 210\\text{ GPa}$, $\\rho \\approx 7850\\text{ kg/m}^3$), elastic waves travel at $c_{\\text{wave}} \\approx 5170\\text{ m/s}$, forcing $\\Delta t < 1\\,\\mu\\text{s}$ on a $5\\text{ mm}$ mesh. Explicit crash codes skip matrix solves per step; implicit robotics simulators [@todorov2012mujoco] [@warp2022] amortize larger steps via GPU batched Newton/PGS solvers.",
      formula:
        "c_{\\text{wave}} = \\sqrt{\\frac{E}{\\rho}}, \\qquad \\Delta t_{\\text{CFL}} = \\frac{\\Delta x}{c_{\\text{wave}}}",
      citations: ["todorov2012mujoco", "warp2022"]
    }
  ]
};
