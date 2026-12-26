import React from "react";
import {
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
  drawDashedLeader,
  drawDragHandle,
  drawPanelFrame,
  drawPillLabel,
  drawPillRow,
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

function formatRegime(r: SignoriniState["regime"]): string {
  return r === "LIFT_OFF" ? "Lift-Off" : r === "STICK" ? "Stick" : "Slip";
}

function getPatchGeometry(safe: SafeRect, showSecondary = true) {
  const layout = computeResponsiveTwoPanels(safe, true, showSecondary, {
    pad: 14,
    gap: 10,
    leftFrac: 0.6,
    topFrac: 0.52,
    minSideBySideW: 520
  });
  const left = layout.left;
  const right = layout.right;
  const stacked = layout.stacked;
  const twoCol = showSecondary && !stacked;

  const headerReserve = left.h < 148 ? 24 : left.w < 460 ? 34 : 36;
  const badgeReserve = left.w < 320 ? 64 : 52;
  const bodyTop = left.y + headerReserve + badgeReserve;
  const bodyH = Math.max(48, left.y + left.h - bodyTop - 8);
  const patchCenter = {
    x: left.x + left.w * 0.5,
    y: bodyTop + bodyH * 0.5
  };
  const halfSize = clamp(Math.min(left.w - 32, bodyH) * 0.24, 20, 82);
  const rotRadius = halfSize * 1.56;

  return {
    left,
    right,
    twoCol,
    stacked,
    patchCenter,
    halfSize,
    rotRadius
  };
}

function getContactGeometry(safe: SafeRect) {
  const pad = safe.w < 460 || safe.h < 340 ? 8 : 16;
  const ax = safe.x + pad;
  const ay = safe.y + pad;
  const aw = Math.max(80, safe.w - pad * 2);
  const ah = Math.max(80, safe.h - pad * 2);

  const groundY = ay + ah * (safe.w < 480 ? 0.72 : 0.67);
  const blockW = clamp(aw * 0.2, 72, 132);
  const blockH = clamp(ah * 0.16, 46, 82);
  const centerX = ax + aw * 0.5;
  const forceScale = clamp(Math.min(aw, ah) * 0.00115, 0.38, 0.92);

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
          "Signorini L-Curve: 0 ≤ g ⊥ λ_n ≥ 0"
        ),
        // L-shaped complementarity manifold (g = 0 axis and λ_n = 0 axis)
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
          "λ_n"
        ),
        h(
          "text",
          { x: ox + 204, y: oy + 15, textAnchor: "end", fontSize: 9, fill: PALETTE.sub },
          "gap g ≥ 0"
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
            x: Math.min(px + 10, W - 96),
            y: Math.max(32, py - 6),
            fontSize: 9.5,
            fontWeight: 700,
            fill: regColor,
            fontFamily: "ui-monospace, monospace"
          },
          `${formatRegime(c.regime)} (g·λ_n=0)`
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
          h("span", null, `Friction Cone |λ_t| ≤ ${mu.toFixed(2)} λ_n`),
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
          h("span", null, "Explicit CFL Ratio Δt / Δt_cfl"),
          h(
            "b",
            { style: { color: dtRatio > 1 ? PALETTE.red : PALETTE.green } },
            `${dtRatio.toFixed(2)}x ${dtRatio > 1 ? "(UNSTABLE)" : "(OK)"}`
          )
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", null, "3-Node Wave Bar ‖u‖_∞"),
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

  // Continuum Hysteresis Loop SVG: continuous ln(λ₁) vs axial stress
  const cState = evalCurrentContinuum(sim, params);
  const W = 276;
  const H = 142;
  const cx = 138;
  const cy = 76;
  const sxScale = 140;
  const syScale = 0.20;

  const toSvg = (strain: number, stress: number) => ({
    x: clamp(cx + strain * sxScale, 16, W - 16),
    y: clamp(cy - stress * syScale, 20, H - 16)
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
  const yYieldTop = clamp(cy - sigmaY * syScale, 20, H - 16);
  const yYieldBot = clamp(cy + sigmaY * syScale, 20, H - 16);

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
        "Axial Stress vs ln(λ₁) True Strain"
      ),
      h(
        "text",
        {
          x: cx + 4,
          y: cy - 260 * syScale + 3,
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "+260 MPa"
      ),
      h(
        "text",
        {
          x: cx + 4,
          y: cy + 260 * syScale + 3,
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "-260 MPa"
      ),
      h(
        "text",
        {
          x: 16,
          y: cy - 3,
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "-0.85"
      ),
      h(
        "text",
        {
          x: W - 16,
          y: cy - 3,
          textAnchor: "end",
          fontSize: 8,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        "+0.85"
      ),
      h(
        "text",
        { x: W - 16, y: yYieldTop - 3, textAnchor: "end", fontSize: 8.5, fill: PALETTE.orange },
        `+σ_y (${sigmaY} MPa)`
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
    "Finite strain invariance E vs linearized strain ε_lin, J₂ radial return F = F_e F_p, Signorini-Coulomb cones, and explicit CFL wave limits.",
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
      body: "Imagine turning a square rubber eraser 45° on a desk without squeezing it, then bending a steel bracket until it stays dented. On screen is a blue `4×4` deformable block inside its dashed gray rest square (`X` = rest coordinates, `x` = deformed coordinates), mapped by deformation gradient `F = dx/dX` and area ratio `J = det(F)` (`1.0` unchanged, `< 1` compressed, `> 1` expanded). Real solids must tell zero-stress rigid rotation apart from genuine stretch.",
      callout: "Spinning a solid rigidly keeps J = 1.00 and creates zero real stretch; bending past yield leaves permanent deformation.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 48,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: false
      },
      visibleLayers: ["patch"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.48, ny: 0.52 }
    },
    {
      id: "intro-2-strain-invariance",
      kicker: "Geometric Strain",
      title: "Why Finite Strain E Cancels Spin While Linear Strain Fails",
      body: "How do we measure true stretch geometrically? Green-Lagrange finite strain `E = ½(FᵀF - I)` compares squared edge lengths after deformation against rest lengths (`‖F dX‖² - ‖dX‖²`). Because pure rotation `F = R` preserves every edge length (`RᵀR = I`), `E` stays identically zero at any angle! Linearized strain `ε_lin = ½(F + Fᵀ) - I` drops quadratic turning terms, creating a **numerical approximation artifact** whose Frobenius size `‖ε_lin‖_F` (root sum of squared entries) falsely balloons.",
      callout: "When the block rotates rigidly, ‖E‖ = 0.000 identically while linearized ‖ε_lin‖ invents phantom compression.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 48,
        mu: 0.45,
        dtRatio: 0.6,
        showGhost: false
      },
      visibleLayers: ["patch"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.08, nx: 0.48, ny: 0.52 }
    },
    {
      id: "intro-3-plasticity",
      kicker: "Elastoplasticity",
      title: "Reversible Spring Stretch vs Permanent Plastic Dent (F = F_e F_p)",
      body: "When a bracket is bent hard, total deformation splits into reversible elastic stretch `F_e` (governed by Neo-Hookean strain energy `Ψ(F_e)`) times permanent plastic dent `F_p` (`F = F_e F_p`). On the right panel, principal stresses `(σ₁, σ₂)` measure tension or compression along the block's two perpendicular stretch axes. Pure pressure squeezing steel equally along both axes (`σ₁ = σ₂`) stretches the ellipse along its 45° diagonal, while shear distortion pushes outward across the purple **von Mises yield ellipse** (`σ₁² - σ₁σ₂ + σ₂² = σ_y²`).",
      callout: "Inside the purple ellipse, elasticity F_e springs back; crossing its boundary locks permanent dent F_p.",
      presetPatch: {
        mode: "continuum",
        sigmaY: 38,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: true
      },
      visibleLayers: ["patch", "yieldEllipse"],
      focusHandles: [],
      hudIndices: [3, 4],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.56, ny: 0.5 }
    },
    {
      id: "intro-4-radial-return",
      kicker: "Return Mapping",
      title: "Deviatoric Distortion, J₂ Radial Return, and Volume-Preserving Slip",
      body: "Deep ocean water squeezes steel uniformly without bending it because plastic flow reacts only to **deviatoric stress** `s` (stress minus uniform pressure). Its intensity is tracked by the second deviatoric invariant `J₂ = ½ s:s` (`σ_vM = √(3 J₂)`). If a tentative elastic **trial stress** overshoots `σ_y`, **J₂ radial return** scales `s` straight back onto the yield ellipse and shifts `F_p` while enforcing `det(F_p) = 1` (plastic crystal slip preserves volume). Open the **Inspector** anytime to watch true strain `ln(λ₁)` and click **Unload (F = R)** to remove elastic stretch while keeping rotation and permanent dent.",
      callout: "J₂ radial return pulls trial stress back onto the ellipse while keeping plastic slip volume-preserving (det F_p = 1).",
      presetPatch: {
        mode: "continuum",
        sigmaY: 35,
        mu: 0.45,
        dtRatio: 0.65,
        showGhost: true
      },
      visibleLayers: ["patch", "yieldEllipse"],
      focusHandles: [],
      hudIndices: [3, 4, 2],
      autoPlay: false,
      camera: { scale: 1.06, nx: 0.54, ny: 0.5 }
    },
    {
      id: "intro-5-contact-cone",
      kicker: "Surface Interfaces",
      title: "Hard Contact: Non-Penetration and the Coulomb Friction Cone",
      body: "Switch to the steel block resting on a rigid floor. Two laws govern solid interfaces: **Signorini complementarity** enforces non-negative clearance gap (`g ≥ 0`), non-adhesive upward normal push (`λ_n ≥ 0`), and `g · λ_n = 0` (the L-curve in the Inspector: push acts only when `g = 0`). **Coulomb friction** caps sideways grip `|λ_t| ≤ μ · λ_n` (with friction `μ` near `0.1` on ice, `0.4` on steel, `0.9` on rubber). The shaded wedge below the floor maps the **floor reaction cone** with the reaction arrow pointing upward from the floor onto the block: green stays stuck, orange hits the cone wall and slips.",
      callout: "Green upward reaction arrows inside the shaded cone stay stuck; orange arrows pinned to the cone wall break free and slip.",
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
      id: "intro-6-cfl-speed",
      kicker: "Wave Speed & Time",
      title: "Acoustic Wave Speed and the Explicit CFL Ceiling",
      body: "Hammering real steel launches a sound wave at `c_wave = √(E/ρ)` (`√(210 GPa / 7850 kg/m³) ≈ 5,170 m/s`), taking just `0.97 μs` to cross a `5 mm` element. Explicit central-difference steppers (`u_{n+1} = 2u_n - u_{n-1} + Δt² a_n`) update each node from immediate neighbors, so the **CFL limit** forbids `Δt > Δx / c_wave`. Exceeding `1.00x` triggers a **purely numerical blowup** (as in explicit `OpenRadioss` if unguarded), whereas implicit **LCP** (Linear Complementarity Problem) solvers like `MJWarp` couple all contacts together to step safely larger.",
      callout: "Keep Δt / Δt_cfl below 1.00x in explicit central difference, or use implicit LCP solves to step safely farther.",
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
      label: "von Mises Yield σ_y",
      min: 15,
      max: 120,
      step: 5,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "continuum") === "continuum"
    },
    {
      kind: "slider",
      key: "mu",
      label: "Friction Coeff μ",
      min: 0.05,
      max: 0.9,
      step: 0.05,
      visibleWhen: (p) => String(p.mode ?? "continuum") === "contact"
    },
    {
      kind: "slider",
      key: "dtRatio",
      label: "Explicit Step Δt / Δt_cfl",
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
      label: "Pure Rotation (45°)",
      description: "‖E‖ = 0.000 exactly while linearized ‖ε_lin‖ falsely explodes.",
      params: { mode: "continuum", sigmaY: 48, dtRatio: 0.6 }
    },
    {
      id: "plastic-dent",
      label: "Plastic Yield Dent",
      description: "Large shear + stretch exceeding σ_y leaves permanent F_p.",
      params: { mode: "continuum", sigmaY: 35, dtRatio: 0.65, showGhost: true }
    },
    {
      id: "contact-slip",
      label: "Signorini Stick → Slip",
      description: "Push laterally outside the Coulomb cone |λ_t| ≤ μ · λ_n.",
      params: { mode: "contact", mu: 0.4, dtRatio: 0.7 }
    },
    {
      id: "cfl-blowup",
      label: "CFL Limit Exceeded",
      description: "Explicit step Δt > Δx / c_wave triggers high-frequency instability.",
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
        { label: "Regime", value: formatRegime(s.regime), tone: regTone },
        { label: "Gap g", value: (s.gap * 1000).toFixed(1), unit: "mm", tone: "blue" },
        { label: "Normal λ_n", value: s.lambdaN.toFixed(1), unit: "N", tone: "ink" },
        { label: "g · λ_n", value: s.complementarity.toFixed(3), tone: "green" },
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
        label: "‖E‖ Strain",
        value: c.normE.toFixed(3),
        tone: c.normE < 1e-4 ? "green" : "blue"
      },
      {
        label: "‖ε_lin‖ Linear",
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
        label: "Plastic ‖E_p‖",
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
      const showCfl = hasLayer(state, "cfl");
      const groundY =
        showCfl && g.aw < 500 ? g.ay + g.ah * 0.78 : g.groundY;
      const liftPx = Math.min(44, s.gap * 160);
      const blockCy = groundY - g.blockH * 0.5 - liftPx;
      const tipX = clamp(
        g.centerX + state.sim.appliedFx * g.forceScale,
        g.ax + 24,
        g.ax + g.aw - 24
      );
      const tipY = clamp(
        blockCy - state.sim.appliedFy * g.forceScale,
        g.ay + 42,
        groundY - 12
      );
      return [
        {
          id: "force_tip",
          x: tipX,
          y: tipY,
          radius: 9,
          label: `F=(${state.sim.appliedFx.toFixed(0)}, ${state.sim.appliedFy.toFixed(0)}) N`
        }
      ].filter((hd) => isHandleFocused(state, hd.id));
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
    const cornerX = clamp(g.patchCenter.x + dx, g.left.x + 20, g.left.x + g.left.w - 20);
    const cornerY = clamp(g.patchCenter.y + dy, g.left.y + 42, g.left.y + g.left.h - 18);

    const rotX = clamp(
      g.patchCenter.x + Math.cos(state.sim.angleRad - Math.PI * 0.5) * g.rotRadius,
      g.left.x + 20,
      g.left.x + g.left.w - 20
    );
    const rotY = clamp(
      g.patchCenter.y + Math.sin(state.sim.angleRad - Math.PI * 0.5) * g.rotRadius,
      g.left.y + 42,
      g.left.y + g.left.h - 18
    );

    const allHandles: DragHandle[] = [
      { id: "deform", x: cornerX, y: cornerY, radius: 8.5, label: "Drag Corner (F)" },
      { id: "rotate", x: rotX, y: rotY, radius: 8.5, label: "Rotate θ" }
    ];
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const mode = String(ctx.params.mode ?? "continuum");
    if (mode === "contact" && handleId === "force_tip") {
      const g = getContactGeometry(ctx.safe);
      const s = evalCurrentContact(sim, ctx.params);
      const groundY = g.aw < 500 ? g.ay + g.ah * 0.78 : g.groundY;
      const liftPx = Math.min(44, s.gap * 160);
      const blockCy = groundY - g.blockH * 0.5 - liftPx;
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
        `μ = ${mu.toFixed(2)} · W = ${state.sim.weightN.toFixed(0)} N`,
        PALETTE.orange
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(inner.x, inner.y, inner.w, inner.h);
      ctx.clip();

      const groundY = showCfl && g.aw < 500 ? g.ay + g.ah * 0.78 : g.groundY;

      // Rigid steel plane + sliding tick marks
      ctx.fillStyle = "#f1f5f9";
      ctx.fillRect(inner.x, groundY, inner.w, inner.y + inner.h - groundY);
      ctx.beginPath();
      ctx.moveTo(inner.x, groundY);
      ctx.lineTo(inner.x + inner.w, groundY);
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1.2;
      const offset = ((state.sim.slipOffset % 24) + 24) % 24;
      for (let hx = inner.x - 24 + offset; hx < inner.x + inner.w + 24; hx += 24) {
        ctx.beginPath();
        ctx.moveTo(hx, groundY);
        ctx.lineTo(hx - 12, groundY + 14);
        ctx.stroke();
      }

      // Block position driven by Signorini gap & 3-node wave bar
      const liftPx = Math.min(44, s.gap * 160) + (s.regime === "LIFT_OFF" ? 0 : waveLiftPx);
      const bx = g.centerX - g.blockW * 0.5 + waveShakeX;
      const by = groundY - g.blockH - liftPx;
      const blockCy = by + g.blockH * 0.5;

      // Friction cone drawn under contact patch; reaction arrow points UPWARD from floor onto block
      if (s.lambdaN > 0) {
        const availBelow = Math.max(28, inner.y + inner.h - groundY - 22);
        const coneH = clamp(s.lambdaN * 0.6, 28, Math.min(90, availBelow));
        const coneHalfW = coneH * mu;
        ctx.beginPath();
        ctx.moveTo(g.centerX, groundY);
        ctx.lineTo(g.centerX - coneHalfW, groundY + coneH);
        ctx.lineTo(g.centerX + coneHalfW, groundY + coneH);
        ctx.closePath();
        ctx.fillStyle = s.regime === "SLIP" ? "rgba(235,104,52,0.16)" : "rgba(27,175,122,0.14)";
        ctx.fill();
        ctx.strokeStyle = s.regime === "SLIP" ? PALETTE.orange : PALETTE.green;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        // Floor reaction force vector (lambda_t, lambda_n) pointing upward onto block
        const rTailX = g.centerX - s.lambdaT * (coneH / Math.max(1, s.lambdaN));
        const rTailY = groundY + coneH;
        drawArrow(ctx, rTailX, rTailY, g.centerX, groundY, {
          color: s.regime === "SLIP" ? PALETTE.orange : PALETTE.green,
          lineWidth: 2.3
        });

        drawPillLabel(
          ctx,
          `Reaction Cone |λ_t| ≤ ${(mu * s.lambdaN).toFixed(0)} N (→ block)`,
          g.centerX,
          Math.min(inner.y + inner.h - 11, groundY + coneH + 12),
          {
            color: s.regime === "SLIP" ? PALETTE.orange : PALETTE.green,
            border: s.regime === "SLIP" ? PALETTE.orange : PALETTE.green,
            bounds: inner
          }
        );
      } else {
        // Gap dimension callout in LIFT_OFF
        drawDashedLeader(ctx, g.centerX, groundY, g.centerX, by + g.blockH, PALETTE.blue);
        drawPillLabel(
          ctx,
          `Gap g = ${(s.gap * 1000).toFixed(1)} mm (λ_n = 0)`,
          g.centerX,
          (groundY + by + g.blockH) * 0.5,
          { color: PALETTE.blue, border: PALETTE.blue, bounds: inner }
        );
      }

      // Draw rigid/elastic block
      const regColor =
        s.regime === "LIFT_OFF"
          ? PALETTE.blue
          : s.regime === "STICK"
          ? PALETTE.green
          : PALETTE.orange;
      const regLabel = formatRegime(s.regime);

      drawRoundedBox(ctx, bx, by, g.blockW, g.blockH, 8, {
        fill: "#ffffff",
        stroke: regColor,
        lineWidth: 2.2,
        shadow: true
      });
      drawPillLabel(ctx, regLabel, g.centerX, blockCy, {
        color: regColor,
        border: `${regColor}66`,
        bg: `${regColor}12`,
        bounds: inner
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
        groundY - 12
      );
      drawArrow(ctx, g.centerX, blockCy, tipX, tipY, {
        color: PALETTE.ink,
        lineWidth: 2.2
      });

      // Top-left regime & complementarity badge (responsive width for narrow screens)
      const narrowContact = inner.w < 490;
      const badgeW = narrowContact ? inner.w - 12 : Math.min(232, inner.w * 0.46);
      const badgeH = narrowContact ? 46 : 54;
      const badgeX = inner.x + (narrowContact ? 6 : 8);
      const badgeY = inner.y + 6;
      drawRoundedBox(ctx, badgeX, badgeY, badgeW, badgeH, 10, {
        fill: "rgba(255,255,255,0.94)",
        stroke: PALETTE.line
      });
      drawBadge(ctx, `Regime: ${regLabel}`, badgeX + badgeW * 0.5, badgeY + 15, regColor, {
        bounds: { x: badgeX + 4, y: badgeY, w: badgeW - 8, h: badgeH }
      });
      drawPillLabel(
        ctx,
        `g·λ_n = ${s.complementarity.toFixed(3)} · λ_t = ${s.lambdaT.toFixed(0)} N`,
        badgeX + badgeW * 0.5,
        badgeY + (narrowContact ? 35 : 40),
        {
          color: PALETTE.sub,
          border: PALETTE.line,
          bounds: { x: badgeX + 4, y: badgeY, w: badgeW - 8, h: badgeH }
        }
      );

      // Top-right explicit CFL warning bar + 3-node wave bar visualizer
      if (showCfl) {
        const cflW = narrowContact ? inner.w - 12 : Math.min(244, inner.w * 0.45);
        const cflX = narrowContact ? inner.x + 6 : inner.x + inner.w - cflW - 8;
        const cflY = narrowContact ? badgeY + badgeH + 6 : inner.y + 6;
        const cflH = narrowContact ? 68 : 80;
        drawRoundedBox(ctx, cflX, cflY, cflW, cflH, 10, {
          fill: cfl.stable ? "rgba(255,255,255,0.94)" : "rgba(227,73,72,0.08)",
          stroke: cfl.stable ? PALETTE.line : PALETTE.red
        });
        drawPillLabel(
          ctx,
          cfl.stable ? `CFL Stable (${dtRatio.toFixed(2)}x)` : `CFL VIOLATED (${dtRatio.toFixed(2)}x)!`,
          cflX + cflW * 0.5,
          cflY + 15,
          {
            color: cfl.stable ? PALETTE.green : PALETTE.red,
            border: cfl.stable ? PALETTE.green : PALETTE.red,
            bounds: { x: cflX + 4, y: cflY, w: cflW - 8, h: cflH }
          }
        );
        // Draw 3-node explicit central-difference elastic wave bar nodes u0, u1, u2
        const barY = cflY + (narrowContact ? 36 : 43);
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
          `‖u‖_∞ = ${formatWaveAmp(bar.amplitudeM)} (c=${cfl.cWave.toFixed(0)} m/s)`,
          cflX + cflW * 0.5,
          cflY + cflH - 12,
          {
            color: cfl.stable ? PALETTE.sub : PALETTE.red,
            border: cfl.stable ? PALETTE.line : PALETTE.red,
            bounds: { x: cflX + 4, y: cflY, w: cflW - 8, h: cflH }
          }
        );
      }

      ctx.restore();

      const handles = lab31ElastoplasticContact.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: PALETTE.ink,
          bounds: inner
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
      g.left.x,
      g.left.y,
      g.left.w,
      g.left.h,
      "2D Material Patch: F = dx/dX = F_e F_p",
      `J = ${cState.J.toFixed(2)} · σ_vM = ${cState.vonMises.toFixed(1)} MPa`,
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
    const cardW = Math.min(leftInner.w - 12, 360);
    const cardX = leftInner.x + 6;
    const cardY = leftInner.y + 4;
    const pureRotLike = cState.normE < 1e-4 && cState.normEpsLin > 0.05;
    const strainPills = [
      {
        text: `‖E‖ = ${cState.normE.toFixed(3)} ${cState.normE < 1e-4 ? "(INVARIANT)" : ""}`,
        color: cState.normE < 1e-4 ? PALETTE.green : PALETTE.blue,
        border: cState.normE < 1e-4 ? PALETTE.green : PALETTE.blue
      },
      {
        text: `‖ε_lin‖ = ${cState.normEpsLin.toFixed(3)} ${pureRotLike ? "(FALSE!)" : ""}`,
        color: pureRotLike ? PALETTE.red : PALETTE.sub,
        border: pureRotLike ? PALETTE.red : PALETTE.line
      }
    ];
    const rowUsedH = drawPillRow(ctx, strainPills, cardX + 6, cardY + 13, Math.max(80, cardW - 12), {
      align: "left",
      rowH: 20
    });
    const psiY = cardY + 14 + rowUsedH;
    drawPillLabel(
      ctx,
      `Ψ(F_e) = ${cState.psi.toFixed(2)} MPa · Plastic ‖E_p‖ = ${cState.plasticStrainEq.toFixed(3)}`,
      cardX + 6,
      psiY,
      {
        align: "left",
        color: PALETTE.sub,
        border: PALETTE.line,
        bounds: leftInner
      }
    );

    ctx.restore();

    // Right/bottom panel: von Mises Yield Ellipse in (σ₁, σ₂) + CFL Bar
    if (g.twoCol || g.stacked) {
      const panelY = g.right.y;
      const panelH = g.right.h;
      const topH = showCfl && showYield ? Math.round(panelH * (g.stacked ? 0.58 : 0.68)) : panelH;
      const botY = showYield ? panelY + topH + 8 : panelY;
      const botH = showYield ? Math.max(46, panelH - topH - 8) : panelH;

      if (showYield) {
        const vmInner = drawPanelFrame(
          ctx,
          g.right.x,
          panelY,
          g.right.w,
          topH,
          "von Mises Yield Ellipse",
          "(σ₁, σ₂) space",
          PALETTE.purple
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(vmInner.x, vmInner.y, vmInner.w, vmInner.h);
        ctx.clip();

        const scale = (Math.min(vmInner.w, vmInner.h) * 0.34) / 260;
        // Axes
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(vmInner.x + 10, vmInner.cy);
        ctx.lineTo(vmInner.x + vmInner.w - 10, vmInner.cy);
        ctx.moveTo(vmInner.cx, vmInner.y + 10);
        ctx.lineTo(vmInner.cx, vmInner.y + vmInner.h - 10);
        ctx.stroke();

        // Compact MPa ticks along σ₁, σ₂ axes
        ctx.font = '500 8px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        const tickStep = 200 * scale >= 30 ? 200 : 100;
        for (const sgn of [-1, 1]) {
          const val = sgn * tickStep;
          const tx = vmInner.cx + val * scale;
          if (tx >= vmInner.x + 22 && tx <= vmInner.x + vmInner.w - 22 && Math.abs(tx - vmInner.cx) >= 28) {
            ctx.beginPath();
            ctx.moveTo(tx, vmInner.cy - 3);
            ctx.lineTo(tx, vmInner.cy + 3);
            ctx.stroke();
            ctx.textAlign = "center";
            ctx.textBaseline = "top";
            ctx.fillText(`${val}`, tx, vmInner.cy + 4);
          }
          const ty = vmInner.cy - val * scale;
          if (ty >= vmInner.y + 20 && ty <= vmInner.y + vmInner.h - 24 && Math.abs(ty - vmInner.cy) >= 18) {
            ctx.beginPath();
            ctx.moveTo(vmInner.cx - 3, ty);
            ctx.lineTo(vmInner.cx + 3, ty);
            ctx.stroke();
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            ctx.fillText(`${val}`, vmInner.cx - 5, ty);
          }
        }

        ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText("σ₁ (MPa)", vmInner.x + vmInner.w - 10, vmInner.cy - 3);
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("σ₂", vmInner.cx + 4, vmInner.y + 8);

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
          vmInner.y + vmInner.h - 11,
          {
            color: cState.yielded ? PALETTE.orange : PALETTE.blue,
            border: cState.yielded ? PALETTE.orange : PALETTE.blue,
            bounds: vmInner
          }
        );
        ctx.restore();
      }

      // Bottom right panel: Explicit CFL Acoustic Wave Limit
      if (showCfl) {
        const cflInner = drawPanelFrame(
          ctx,
          g.right.x,
          botY,
          g.right.w,
          botH,
          "Explicit CFL Wave Limit",
          `Δt / Δt_cfl = ${dtRatio.toFixed(2)}x`,
          cfl.stable ? PALETTE.green : PALETTE.red
        );
        const barW = Math.max(40, cflInner.w - 16);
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
            ? `STABLE: Δt_cfl = ${(cfl.dtCfl * 1e6).toFixed(2)} μs`
            : `BLOW-UP: Δt > Δx / c_wave!`,
          cflInner.cx,
          cflInner.y + cflInner.h - 11,
          {
            color: cfl.stable ? PALETTE.green : PALETTE.red,
            border: cfl.stable ? PALETTE.green : PALETTE.red,
            bounds: cflInner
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
        accent: hd.id === "rotate" ? PALETTE.purple : PALETTE.orange,
        bounds: leftInner
      });
    }
  },
  Inspector: Lab31Inspector,
  steps: [
    {
      id: "finite-strain",
      title: "Finite Strain F & Rotational Invariance",
      body: "We begin this mechanics arc by separating true stretch from pure rigid rotation. Spinning a real steel block in empty space creates **zero physical stretch or stress**. Green-Lagrange finite strain `E = ½(FᵀF - I)` cancels rotations identically, whereas nonzero `‖ε_lin‖` is a **small-angle math approximation artifact** that makes naive linear-FEA parts inflate artificially when turned. Spin the blue grid inside its dashed gray rest outline and compare both readouts.",
      tryPrompt:
        "Drag **Rotate θ** past 45° without stretching and compare the Green-Lagrange norm vs linearized strain.",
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
        prompt: "Rotate the block to at least 45° while keeping Green-Lagrange ‖E‖ < 0.04",
        check: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          return Math.abs(sim.angleRad) >= Math.PI / 4 - 0.04 && c.normE < 0.04;
        },
        progressText: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          const deg = Math.abs((sim.angleRad * 180) / Math.PI);
          return `θ = ${deg.toFixed(0)}° / 45° · ‖E‖ = ${c.normE.toFixed(3)} · ‖ε_lin‖ = ${c.normEpsLin.toFixed(3)}`;
        },
        insight:
          "Because F = R satisfies RᵀR = I, finite Green-Lagrange strain E stays zero under any rigid rotation."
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
      bridgePages: [
        {
          id: "bridge-strain-to-yield",
          kicker: "Concept Bridge",
          title: "Opening the von Mises Yield Ellipse in (σ₁, σ₂) Space",
          body: "Step 1 isolated true stretch `E` from rigid spin. Now the right panel opens the **von Mises yield ellipse** plotted in principal stresses `(σ₁, σ₂)` (normal tensions along the block's two stretch axes). Stretching pushes the stress dot outward: if trial deviatoric distortion `s` crosses yield strength `σ_y`, J₂ radial return scales `s` back onto the ellipse while keeping plastic slip volume-preserving (`det F_p = 1`). After yielding, open the Inspector and click **Unload (F = R)** to remove elastic stretch and verify that the purple dent `F_p` remains.",
          callout: "Watch the stress dot in (σ₁, σ₂) exit the purple ellipse, then click Unload (F = R) in the Inspector to prove the dent stays.",
          presetPatch: {
            mode: "continuum",
            sigmaY: 40,
            mu: 0.45,
            dtRatio: 0.65,
            showGhost: true
          },
          visibleLayers: ["patch", "yieldEllipse"],
          focusHandles: [],
          hudIndices: [3, 4, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Now that true stretch is isolated from rotation, we ask when metal stops springing back. Von Mises yield is the distortion limit where ductile steel shifts from reversible elasticity to permanent plastic flow. Drag the corner handle outward until the dot exits the purple yield ellipse, turning the patch orange and leaving a purple dashed dent `F_p`, then test **Unload (F = R)** in the Inspector.",
      tryPrompt:
        "Drag **Drag Corner (F)** outward (or lower **σ_y**) until permanent plastic strain ‖E_p‖ ≥ 0.04, then try **Unload (F = R)** in the Inspector.",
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
        prompt: "Exceed von Mises yield so permanent plastic strain ‖E_p‖ ≥ 0.04",
        check: (sim, params) => evalCurrentContinuum(sim, params).plasticStrainEq >= 0.04,
        progressText: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          return `Plastic ‖E_p‖ = ${c.plasticStrainEq.toFixed(3)} / 0.040 · σ_vM = ${c.vonMises.toFixed(1)} MPa`;
        },
        insight:
          "Radial return projects trial stress back onto the von Mises surface and updates F_p, locking in a permanent dent."
      },
      takeaway:
        "Multiplicative elastoplasticity F = F_e F_p records permanent yielding via J₂ radial return whenever stress hits the yield surface.",
      whyExplanation:
        "Pushing the stress state outside the yield ellipse permanently shifted the stress-free reference shape, proving that plastic deformation depends on load history rather than current stretch alone. Nonlinear structural solvers track this plastic state F_p so unloading leaves realistic permanent dents instead of snapping back like rubber.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Multiplicative J₂ Return Mapping",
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
          body: "Steps 1 and 2 tracked stress inside a single continuous block (`E` and `F = F_e F_p`). Real parts also bump into floors, presses, and barriers where forces switch sharply between open air, static stick, and sliding slip. Signorini complementarity enforces non-negative gap `g ≥ 0` and non-adhesive upward normal push `λ_n ≥ 0` (`g · λ_n = 0`), while Coulomb friction traps sideways grip `|λ_t| ≤ μ · λ_n` inside the shaded reaction cone whose arrow points upward from the floor onto the block.",
          callout: "When sideways push exceeds μ · λ_n, the upward reaction arrow pins to the cone wall and the block accelerates sideways.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
          visibleLayers: ["contact"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
        }
      ],
      body: "Moving from internal stress to surface interfaces, we now test how solids push and grip without overlapping. Signorini-Coulomb contact forbids interpenetration or tension while capping sideways friction at `μ · λ_n`. Drag the black applied-force arrow on the block until the upward floor reaction arrow hits the shaded friction cone wall and turns orange to slip.",
      tryPrompt:
        "Drag the **Force Tip** sideways (or lower **μ**) to break static stick and push the reaction onto the Coulomb cone boundary.",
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
        prompt: "Push tangential force past μ · λ_n to trigger Slip",
        check: (sim, params) => evalCurrentContact(sim, params).regime === "SLIP",
        progressText: (sim, params) => {
          const s = evalCurrentContact(sim, params);
          return `Regime: ${formatRegime(s.regime)} · Cone use ${(s.coneRatio * 100).toFixed(0)}%`;
        },
        insight:
          "Once |F_x| exceeds μ · λ_n, tangential force saturates on the cone boundary and the block accelerates sideways."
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
        note: "Complementarity $g\\cdot\\lambda_n = 0$ forbids both overlap and adhesive tension, while Coulomb friction switches sharply between Stick and Slip [@acary2008].",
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
          body: "Contact laws tell you the forces at a single instant, but advancing a whole mesh forward in time creates a strict speed limit. An explicit central-difference integrator updates each node strictly from its immediate neighbors' previous state. Therefore a stress wave traveling at acoustic speed `c_wave = √(E / ρ)` cannot jump past one mesh element `Δx` in a single timestep `Δt`. Crossing `Δt / Δt_cfl > 1.0` causes numerical energy to explode exponentially, which is why explicit steel crash codes need sub-microsecond steps whereas implicit Newton/LCP solvers solve coupled equations to stay stable.",
          callout: "Stiff steel (high E, modest ρ) sends elastic waves at ~5,170 m/s, shrinking explicit Δt_cfl below 1 microsecond on 5 mm meshes.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.5, dtRatio: 0.85, showGhost: true },
          visibleLayers: ["contact", "cfl"],
          focusHandles: [],
          hudIndices: [4, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Contact laws give instantaneous forces, yet advancing a stiff mesh in time hits a strict stability ceiling. The Courant-Friedrichs-Lewy (CFL) limit requires each explicit timestep to stay shorter than the acoustic wave transit time across one element (`Δt_cfl = Δx / √(E/ρ)`). Slide the step ratio past `1.00x` and watch the three-node bar in the CFL card turn red and explode.",
      tryPrompt:
        "Slide **Explicit Step Δt / Δt_cfl** above 1.00x to watch the 3-node bar blow up, then answer the Concept Check.",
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
        prompt: "Push Explicit Step Δt / Δt_cfl above 1.05x to trigger the 3-node wave bar blow-up",
        check: (sim, params) =>
          Number(params.dtRatio ?? 0.85) > 1.05 && sim.waveBar.amplitudeM > 5e-4,
        progressText: (sim, params) => {
          const r = Number(params.dtRatio ?? 0.85);
          return `Δt / Δt_cfl = ${r.toFixed(2)}x · ‖u‖_∞ = ${formatWaveAmp(sim.waveBar.amplitudeM)}`;
        },
        insight:
          "When Δt exceeds Δx / c_wave, central difference amplifies the highest mesh frequency exponentially."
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
        hint: "Check the CFL card formula: acoustic wave speed c = √(E / ρ) sets Δt_cfl = Δx / c.",
        explanation:
          "In stiff steel (E = 210 GPa), longitudinal waves travel near 5,170 m/s, forcing explicit central difference steps below Δx / c_wave while implicit Newton/LCP solvers step larger [@todorov2012mujoco; @warp2022]."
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
        "When a square block rotates rigidly by 60° with zero stretching (F = R), how do Green-Lagrange finite strain E and linearized strain ε_lin behave?",
      options: [
        "Both E and ε_lin grow equally with angle θ.",
        "E stays identically zero because RᵀR = I, while ε_lin falsely predicts compression.",
        "E explodes toward infinity while ε_lin stays zero.",
        "Both become negative because rotation shrinks material volume."
      ],
      correctIndex: 1,
      hint: "Evaluate E = ½(FᵀF - I) when F is an orthogonal rotation matrix R satisfying RᵀR = I.",
      explanation:
        "Green-Lagrange strain depends on FᵀF, which cancels rigid rotations identically, whereas linearized strain ½(F + Fᵀ) - I ignores quadratic terms and invents phantom compression.",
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
        "What physical situation does the Signorini complementarity rule 0 ≤ g, 0 ≤ λ_n, and g · λ_n = 0 enforce at a floor interface?",
      options: [
        "Surfaces must always stay glued together with tensile force.",
        "Normal force λ_n grows proportionally to how far the block sinks below the floor.",
        "Friction coefficient μ must equal 1.0 for every contact pair.",
        "No interpenetration (g ≥ 0), no adhesive pulling (λ_n ≥ 0), and contact force acts only when the gap is closed (g = 0)."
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
      hint: "Plug λ_n = 100 N and μ = 0.40 directly into the friction cone inequality |λ_t| ≤ μ · λ_n.",
      explanation:
        "Static friction can resist horizontal pushes up to μ · λ_n = 0.40 × 100 = 40 N; beyond that, the reaction pins to the cone edge and the block slips.",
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
        "It cuts in half because Δt_cfl = Δx / √(E / ρ) scales linearly with Δx.",
        "It stays unchanged because sound speed depends only on total part mass.",
        "It drops by a factor of four because wave speed doubles."
      ],
      correctIndex: 1,
      hint: "Examine how Δx enters Δt_cfl = Δx / c_wave when c_wave = √(E / ρ) stays constant.",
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
        "Finite-strain elastoplasticity decomposes $F = F_e F_p$ [@simo1998]. Hyperelastic stress derives from Neo-Hookean energy $\\Psi(F_e)$ on the elastic intermediate configuration, while J₂ radial return scales the deviatoric trial stress $\\mathbf{s}^{\\text{trial}}$ back to $\\sqrt{\\frac{3}{2}}\\|\\mathbf{s}\\|_F = \\sigma_y$ and enforces isochoric plastic flow $\\det(F_p) = 1$.",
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
