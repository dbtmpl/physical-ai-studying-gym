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
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Plasticity & Contact",
      body: "Spin a square rubber eraser on a desk, and it feels zero internal stress; bend a steel paperclip too far, and it stays dented forever. In this lab, you will explore how solid mechanics separates harmless rigid spin from true stretching, tracks permanent metal denting, models rigid floor contact and friction, and obeys the acoustic speed limit in crash simulations.",
      callout: "Finite strain invariance E vs linearized strain ε_lin, J₂ radial return F = F_e F_p, Signorini-Coulomb cones, and explicit CFL wave limits.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Continuum Mechanics",
      title: "Separating Rigid Spin, True Stretch, and Permanent Denting",
      body: "Look at the canvas right now. The blue `4×4` deformable block sits over its dashed gray rest outline. Each original material point $X$ moves to a new deformed position $x$.\n\nTo summarize local stretching and turning at a glance, we package the spatial derivatives into a small `2×2` matrix called the **deformation gradient**, $F = \\partial x / \\partial X$. Its determinant $J = \\det(F)$ is the local **area ratio**: gut-check $J = 1$ (unchanged area, like pure spin), $J < 1$ (squeezed smaller), and $J > 1$ (stretched larger). Next, we see how strain formulas either respect or break pure rigid rotation.",
      callout: "Spinning a solid rigidly keeps area ratio $J = 1.00$ and creates zero true stretch, whereas bending past yield leaves permanent shape change.",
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
      body: "Slide 1 introduced the deformation gradient $F$ to map rest points to deformed points. Now we need a **strain** measure that stays strictly zero whenever a solid merely spins in space, because spinning steel stores zero elastic energy.\n\nStart with the naive shortcut used in older small-angle textbooks: drop quadratic terms to get **linearized strain** $\\varepsilon_{\\text{lin}} = \\frac{1}{2}(F + F^T) - I$. Gut-check what breaks on a pure `90°` rigid spin ($F = R$): $\\cos(90^\\circ) = 0$, so $\\varepsilon_{\\text{lin}} = -I$ invents massive phantom compression! That fake stress is a pure **numerical approximation artifact**, not real physics.\n\nHow do we cancel rigid spin cleanly at *every* angle? Compare squared deformed lengths against squared rest lengths using $F^T F$, because any pure rotation satisfies $R^T R = I$. That gives **Green-Lagrange finite strain**:\n\n$E = \\frac{1}{2}(F^T F - I)$\n\nGut-check $F = R$: $R^T R - I = 0$ identically at `45°`, `90°`, or `180°`! Next, we keep true strain $E$ and ask what happens when stretching grows strong enough to bend metal permanently.",
      callout: "Under pure rigid rotation, finite strain $\\|E\\|$ stays strictly `0.000`, while linearized $\\|\\varepsilon_{\\text{lin}}\\|$ invents phantom compression.",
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
      body: "Slide 2 separated true deformation from harmless rigid spin. Pull a steel bracket gently and it springs right back; bend it hard and it stays dented forever. To capture both behaviors cleanly, continuum mechanics splits total deformation into a product of two maps:\n\n$F = F_e F_p$\n\nFirst, $F_p$ locks in the **permanent plastic dent** inside the metal's crystal lattice. Second, $F_e$ tracks the **reversible elastic stretch** that still wants to snap back like a spring. Gut-check the elastic limit: before yielding, $F_p = I$, so $F = F_e$ rebounds completely.\n\nLook at the right panel now. It plots **principal stresses** $(\\sigma_1, \\sigma_2)$ in **megapascals** (`MPa`, newtons per square millimeter) along the block's two perpendicular stretch axes. Equal all-around squeezing ($\\sigma_1 = \\sigma_2$) stays along the diagonal inside the purple **von Mises yield ellipse**, where metal stays safely elastic. Pushing outward in shear crosses that purple wall at the alloy's **yield strength** $\\sigma_y$, turning the block orange and updating $F_p$. Next, we see how solvers pull an overshooting stress back onto that ellipse.",
      callout: "Inside the purple yield ellipse, elastic stretch $F_e$ rebounds completely; crossing the boundary locks permanent dent $F_p$ into the material.",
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
      title: "Deviatoric Distortion, J2 Radial Return, and Volume-Preserving Slip",
      body: "Slide 3 showed that uniform all-around squeezing sits safely inside the yield ellipse. Picture a steel submarine hull at the bottom of the ocean: huge uniform water pressure squeezes it from every side without denting it, because metal crystal planes slip only under shape-changing shear.\n\nSubtracting average pressure from total stress leaves that pure shape-changing part, called **deviatoric stress** $\\mathbf{s}$. Its overall intensity is tracked by the second deviatoric invariant $J_2 = \\frac{1}{2}\\mathbf{s}:\\mathbf{s}$ (half the sum of squared entries of $\\mathbf{s}$), giving the **von Mises equivalent stress** $\\sigma_{\\text{vM}} = \\sqrt{3 J_2}$.\n\nDuring each step, the solver first guesses a purely elastic **trial stress**. Whenever that guess overshoots $\\sigma_y$, $J_2$ **radial return** shrinks $\\mathbf{s}$ straight back onto the purple boundary and moves the excess stretch into $F_p$. Because sliding metal atoms do not pack closer together, plastic flow preserves volume ($\\det F_p = 1$). Unloading back to pure spin ($F = R$) relaxes $F_e$ while leaving $F_p$ behind as a permanent dent; next, we move from inside a block to surfaces colliding with a floor.",
      callout: "Radial return pulls overshooting trial stress back onto the purple ellipse while keeping permanent plastic slip volume-preserving ($\\det F_p = 1$).",
      manimVideo: {
        src: "manim/lab31_von_mises_radial_return_3d.mp4",
        caption: "In 3D principal stress space (σ₁, σ₂, σ₃), the von Mises yield boundary is an open circular cylinder around the hydrostatic diagonal σ₁ = σ₂ = σ₃, making J₂ radial return an orthogonal projection onto the cylinder wall."
      },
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
      body: "Slides 1 through 4 tracked stresses inside a single block. Real machines also push, grip, and slide against rigid walls and floors, where contact forces switch sharply between open air, static stick, and sliding slip. Look at the steel block resting on the rigid floor under gravity and an applied push arrow.\n\nTwo exact physical laws govern this interface with zero soft-spring fudge. First, **Signorini complementarity** packs three common-sense rules together: clearance gap stays non-negative ($g \\ge 0$), the floor can push upward but never pull like glue ($\\lambda_n \\ge 0$), and upward push acts only when touching ($g \\cdot \\lambda_n = 0$). Gut-check both states: in mid-air ($g > 0$), force must be `0`; in contact ($g = 0$), upward force can be positive.\n\nSecond, **Coulomb friction** caps sideways grip at $|\\lambda_t| \\le \\mu \\lambda_n$, where **friction coefficient** $\\mu$ is near `0.1` on ice, `0.4` on steel, and `0.9` on rubber. The shaded wedge below the floor draws this **friction cone**: green floor reaction arrows inside the wedge stay stuck, while orange arrows pinned to the cone wall break free and slide. Next, we see how fast sound waves in steel limit simulation timesteps.",
      callout: "Green upward floor reaction arrows inside the shaded wedge stay stuck; orange arrows pinned to the cone wall break free and slide.",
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
      body: "Slide 5 described contact forces at one frozen instant. Simulating a full crash or impact means stepping an entire mesh forward in time. Strike a real steel bar with a hammer, and a sound wave races through it at acoustic speed $c_{\\text{wave}} = \\sqrt{E / \\rho}$, where $E$ is stiffness (`210 GPa`) and $\\rho$ is density (`7,850 kg/m³`). That works out to `5,170 m/s`, crossing a `5 mm` mesh cell in under one microsecond!\n\nAn **explicit central-difference** solver updates each mesh node using only its immediate neighbors from the previous tick, avoiding big matrix solves. That local stencil obeys the **Courant-Friedrichs-Lewy (CFL) limit**: timestep $\\Delta t$ must stay below one wave crossing time:\n\n$\\Delta t \\le \\Delta t_{\\text{CFL}} = \\frac{\\Delta x}{c_{\\text{wave}}}$\n\nCrossing `1.00x` triggers a **purely numerical explosion** on the three-node bar, whereas implicit **Linear Complementarity Problem (LCP)** solvers couple all contacts together to take much larger stable steps. Next, you will take the controls across all four mechanics experiments.",
      callout: "Explicit central difference must stay below `1.00x` of the acoustic CFL limit, while implicit LCP solvers couple nodes to step much farther.",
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
      body: "Slide 2 contrasted Green-Lagrange finite strain $E = \\frac{1}{2}(F^T F - I)$ against small-angle linearized strain $\\varepsilon_{\\text{lin}} = \\frac{1}{2}(F + F^T) - I$. Right now, the blue `4×4` deformable block rests near `5°` inside its dashed gray rest outline with zero stretch, so both norms $\\|E\\|$ and $\\|\\varepsilon_{\\text{lin}}\\|$ sit close to zero.\n\nA junior engineer inspects this small-angle baseline and conjectures that linearized strain $\\varepsilon_{\\text{lin}}$ stays accurately near zero for any pure rigid turn, provided the block's side lengths never stretch or shear.\n\nPut that conjecture to the test under a large rigid rotation (at least `45°`) without stretching the block.",
      tryPrompt:
        "Falsify the small-angle conjecture by testing a large rigid rotation (at least `45°`) with negligible stretch, and observe how $\\|E\\|$ and $\\|\\varepsilon_{\\text{lin}}\\|$ respond.",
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
        prompt: "Reach a large rigid rotation (at least `45°`) while keeping true finite strain near zero so linearized error clearly separates from $\\|E\\|$.",
        hint: "If a pure rigid turn $F = R(\\theta)$ preserves every edge length ($R^T R = I$), how does $\\frac{1}{2}(F^T F - I)$ behave compared to $\\frac{1}{2}(F + F^T) - I$ once $\\theta$ grows well past small angles?",
        check: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          return Math.abs(sim.angleRad) >= Math.PI / 4 - 0.04 && c.normE < 0.04;
        },
        progressText: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          const deg = Math.abs((sim.angleRad * 180) / Math.PI);
          return `θ = ${deg.toFixed(0)}° · ‖E‖ = ${c.normE.toFixed(3)} · ‖ε_lin‖ = ${c.normEpsLin.toFixed(3)}`;
        },
        insight:
          "Because a pure rotation $F = R$ satisfies $R^T R = I$, finite Green-Lagrange strain $E$ stays strictly zero under any rigid turn."
      },
      takeaway:
        "Green-Lagrange finite strain $E$ cancels rigid rotations identically, whereas linearized strain invents phantom compression.",
      whyExplanation:
        "You just refuted the small-angle conjecture directly on the deformable grid. Rotating the block rigidly kept $F^T F = R^T R = I$, holding finite strain $\\|E\\|$ strictly at `0.000`. Dropping the quadratic term $\\frac{1}{2}\\nabla\\mathbf{u}^T\\nabla\\mathbf{u}$, however, made $\\|\\varepsilon_{\\text{lin}}\\|_F = \\sqrt{2}(1 - \\cos\\theta)$ fabricate fake isotropic compression.\n\nThat phantom stress is a purely numerical approximation artifact. The engineering tradeoff is that objective finite-strain mechanics requires nonlinear Newton iterations rather than a single constant linear stiffness matrix.",
      camera: { scale: 1.12, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Finite vs Linearized Strain",
        formula:
          "E = \\tfrac{1}{2}(F^T F - I) = \\tfrac{1}{2}(U^2 - I), \\qquad \\varepsilon_{\\text{lin}} = \\tfrac{1}{2}(F + F^T) - I",
        note: "Under pure rigid rotation $F = R(\\theta)$, $R^T R = I$ forces $E = 0$, whereas $\\|\\varepsilon_{\\text{lin}}\\|_F = \\sqrt{2}(1 - \\cos\\theta)$ grows artificially with turn angle.",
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
          title: "Opening the von Mises Yield Ellipse in Principal Stress Space",
          body: "Step 1 isolated true geometric stretch $E$ from rigid spin. Now the right panel opens the **von Mises yield ellipse** plotted in principal stresses $(\\sigma_1, \\sigma_2)$, which are the two perpendicular tension or compression values acting along the block's main stretch axes. As long as the stress dot stays inside the purple ellipse, the metal behaves like a reversible spring.\n\nWhen heavy stretching or shearing pushes the tentative elastic **trial stress** past yield strength $\\sigma_y$, $J_2$ radial return scales the shape-changing deviatoric stress $\\mathbf{s}$ straight back onto the boundary. That excess stretch transfers permanently into the plastic factor $F_p$ while preserving material volume ($\\det F_p = 1$), so later unloading back to pure rotation ($F = R$) relaxes $F_e$ while leaving the purple dented shape behind.",
          callout: "Inside the purple $(\\sigma_1, \\sigma_2)$ ellipse deformation rebounds elastically; crossing the boundary locks permanent plastic dent $F_p$ into the solid.",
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
      body: "Right now, the blue steel block starts lightly stretched inside the `40 MPa` purple von Mises yield ellipse on the right, with zero accumulated plastic strain ($\\|E_p\\| = 0.000$). Every deformation inside this elastic interior stores only reversible spring energy in $F_e$.\n\nAn analyst inspects this calm elastic baseline and assumes that any smooth stretch or shear applied to the block remains fully reversible ($F_p = I$) once external loads are released.\n\nTest where reversibility actually breaks down by finding a deformation or material-strength regime that locks in measurable permanent plastic strain ($\\|E_p\\| \\ge 0.04$).",
      tryPrompt:
        "Falsify the pure-reversibility assumption by driving the solid into permanent plastic yielding ($\\|E_p\\| \\ge 0.04$) and observing the residual $F_p$ dent.",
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
        prompt: "Cross the elastic limit so permanent plastic strain accumulates to at least $\\|E_p\\| = 0.04$.",
        hint: "What inequality between deviatoric von Mises stress $\\sigma_{\\text{vM}}$ and yield strength $\\sigma_y$ must be exceeded before $J_2$ radial return updates the permanent factor $F_p$?",
        check: (sim, params) => evalCurrentContinuum(sim, params).plasticStrainEq >= 0.04,
        progressText: (sim, params) => {
          const c = evalCurrentContinuum(sim, params);
          return `Plastic ‖E_p‖ = ${c.plasticStrainEq.toFixed(3)} · σ_vM = ${c.vonMises.toFixed(1)} MPa`;
        },
        insight:
          "Radial return projects overshooting trial stress back onto the von Mises surface and updates $F_p$, locking in a permanent dent."
      },
      takeaway:
        "Multiplicative elastoplasticity $F = F_e F_p$ records permanent yielding via $J_2$ radial return whenever distortion hits the yield surface.",
      whyExplanation:
        "You just triggered a nonlinear elastoplastic return-mapping update. Once deviatoric distortion pushed trial stress past $\\sigma_y$, $J_2$ radial return scaled $\\mathbf{s}$ straight onto the purple yield boundary and permanently updated the volume-preserving plastic factor $F_p$ ($\\det F_p = 1$).\n\nUnloading back to pure rotation relaxes only elastic stretch $F_e$, leaving the purple dent behind. The systems tradeoff is memory: crash and forming solvers must store history-dependent $F_p$ tensors at every quadrature point across the entire mesh.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Multiplicative J2 Return Mapping",
        formula:
          "F = F_e F_p, \\qquad f(\\boldsymbol{\\sigma}) = \\sqrt{\\tfrac{3}{2}}\\|\\mathbf{s}\\|_F - \\sigma_y \\le 0",
        note: "When trial deviatoric stress exceeds $\\sigma_y$, radial return scales $\\mathbf{s}$ back onto the yield cylinder while keeping plastic slip isochoric ($\\det F_p = 1$).",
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
          body: "Steps 1 and 2 tracked forces inside a single continuous block using strain $E$ and plasticity $F = F_e F_p$. Real mechanical parts also collide with rigid floors, tools, and barriers where boundary forces switch abruptly between open air, static stick, and sliding slip.\n\nSignorini complementarity enforces a non-negative clearance gap ($g \\ge 0$) and a non-adhesive upward normal push ($\\lambda_n \\ge 0$) that acts only when the gap is zero ($g \\cdot \\lambda_n = 0$). Alongside that vertical push, Coulomb friction caps sideways resistance inside the shaded cone $|\\lambda_t| \\le \\mu \\lambda_n$, drawn around the upward floor reaction arrow. Next, you will put that stick-to-slip boundary to the test.",
          callout: "When sideways push exceeds $\\mu \\lambda_n$, the upward floor reaction pins to the cone wall and the block accelerates sideways.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
          visibleLayers: ["contact"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
        }
      ],
      body: "On screen right now, the steel block presses onto the rigid floor in static **Stick**. Its green upward reaction arrow sits comfortably inside the shaded Coulomb cone ($\\mu = 0.45$), using roughly half of its available static grip.\n\nA robotics student sees the block sitting firmly planted under positive normal load ($\\lambda_n > 0$) and conjectures that as long as the block stays pressed against the floor, static friction will automatically match any lateral push without letting it slide.\n\nTest that conjecture and find a loading or surface-grip regime where static equilibrium breaks into active **Slip**.",
      tryPrompt:
        "Falsify the unlimited-grip conjecture by finding a loading or friction regime where static equilibrium saturates and the block enters active **Slip**.",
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
        prompt: "Break static equilibrium so the block transitions from **Stick** into active sliding **Slip** on the Coulomb cone boundary.",
        hint: "In Coulomb's friction cone $|\\lambda_t| \\le \\mu\\,\\lambda_n$, which two factors decide whether sideways demand exceeds maximum static grip?",
        check: (sim, params) => evalCurrentContact(sim, params).regime === "SLIP",
        progressText: (sim, params) => {
          const s = evalCurrentContact(sim, params);
          return `Regime: ${formatRegime(s.regime)} · Cone use ${(s.coneRatio * 100).toFixed(0)}%`;
        },
        insight:
          "Once sideways demand exceeds $\\mu \\lambda_n$, tangential friction saturates on the cone edge and the leftover net force accelerates the block."
      },
      takeaway:
        "Hard contact pairs unilateral non-penetration complementarity with a Coulomb friction cone bounding tangential grip.",
      whyExplanation:
        "You just triggered the exact stick-to-slip switch of Signorini-Coulomb contact. Because sideways grip is capped at $|\\lambda_t| \\le \\mu\\,\\lambda_n$, either raising sideways push or lowering $\\mu$ (or reducing normal load $\\lambda_n$) pins the reaction arrow onto the cone wall, leaving an unbalanced lateral force that accelerates the block.\n\nThat abrupt mode switch is genuine rigid-body physics, and its nonsmooth kinks create a major challenge for differentiable contact optimization in Lab 3.2.",
      camera: { scale: 1.14, nx: 0.48, ny: 0.58 },
      formalization: {
        label: "Formalize Signorini-Coulomb Complementarity",
        formula:
          "0 \\le g \\perp \\lambda_n \\ge 0, \\qquad |\\lambda_t| \\le \\mu\\,\\lambda_n",
        note: "Complementarity $g\\cdot\\lambda_n = 0$ forbids both overlap and adhesive tension, while the friction cone creates a sharp switch between Stick and Slip.",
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
          body: "Contact laws tell you the forces at one frozen instant, yet simulating a full structure in motion requires stepping a mesh forward in time. An **explicit central-difference** solver updates every node using only its immediate neighbors from the prior step, avoiding expensive linear matrix solves.\n\nThat local communication creates a strict physical speed limit: an elastic sound wave racing at $c_{\\text{wave}} = \\sqrt{E / \\rho}$ cannot jump past one mesh cell of size $\\Delta x$ in a single step $\\Delta t$. Whenever $\\Delta t$ exceeds $\\Delta t_{\\text{CFL}} = \\Delta x / c_{\\text{wave}}$, numerical waves amplify exponentially. Because steel sends sound near `5,170 m/s`, explicit crash codes must use sub-microsecond steps, whereas implicit Newton and LCP solvers couple all nodes to step safely larger.",
          callout: "Stiff steel sends elastic waves near `5,170 m/s`, shrinking explicit $\\Delta t_{\\text{CFL}}$ below one microsecond on millimeter crash meshes.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.5, dtRatio: 0.85, showGhost: true },
          visibleLayers: ["contact", "cfl"],
          focusHandles: [],
          hudIndices: [4, 2],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the right panel, the explicit central-difference stepper starts at `0.85x` of the acoustic **Courant-Friedrichs-Lewy (CFL)** limit $\\Delta t_{\\text{CFL}} = \\Delta x / \\sqrt{E / \\rho}$, keeping the three-node steel wave bar bounded and stable.\n\nA simulation engineer wants to finish a crash run faster and claims that nudging an explicit timestep modestly above `1.00x` of the CFL ceiling only introduces mild wave-timing inaccuracy while staying safely bounded.\n\nTest that claim on the live three-node bar to see whether the discrete solution stays bounded or erupts into numerical instability, then answer the Concept Check.",
      tryPrompt:
        "Falsify the mild-inaccuracy claim by pushing the explicit stepper into a regime where the three-node wave bar destabilizes into numerical blowup, then answer the Concept Check.",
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
        prompt: "Enter an explicit timestep regime where the three-node steel wave bar amplifies into numerical blowup.",
        hint: "What happens to the central-difference amplification factor once an acoustic wave travels farther than one element length $\\Delta x$ during a single explicit tick $\\Delta t$?",
        check: (sim, params) =>
          Number(params.dtRatio ?? 0.85) > 1.05 && sim.waveBar.amplitudeM > 5e-4,
        progressText: (sim, params) => {
          const r = Number(params.dtRatio ?? 0.85);
          return `Δt / Δt_cfl = ${r.toFixed(2)}x · ‖u‖_∞ = ${formatWaveAmp(sim.waveBar.amplitudeM)}`;
        },
        insight:
          "When $\\Delta t$ exceeds $\\Delta x / c_{\\text{wave}}$, central difference amplifies the highest mesh frequency exponentially."
      },
      microCheck: {
        question:
          "A crash team halves the smallest element length $\\Delta x$ from `6 mm` to `3 mm` and also swaps mild steel for a stiffer alloy with `4x` the Young's modulus $E$ at the same density $\\rho$. A teammate estimates explicit central difference needs `2x` as many steps per crash. What is the flaw in their estimate?",
        options: [
          "They actually need `8x` more steps, because $\\Delta t_{\\text{CFL}}$ scales inversely with $E$ rather than $\\sqrt{E}$.",
          "They actually need `4x` more steps: halving $\\Delta x$ cuts $\\Delta t_{\\text{CFL}}$ in half, and quadrupling $E$ doubles acoustic wave speed $c_{\\text{wave}} = \\sqrt{E / \\rho}$, halving $\\Delta t_{\\text{CFL}}$ a second time.",
          "They only need `2x` more steps, because wave speed $c_{\\text{wave}}$ depends only on density $\\rho$ and ignores $E$.",
          "They need the exact same step count, because plastic yielding caps acoustic wave speed once $\\sigma_y$ is reached."
        ],
        correctIndex: 1,
        hint: "How do $\\Delta x$ and $\\sqrt{E / \\rho}$ each scale inside $\\Delta t_{\\text{CFL}} = \\Delta x / \\sqrt{E / \\rho}$ when $\\Delta x \\to \\Delta x / 2$ and $E \\to 4E$?",
        explanation:
          "In $\\Delta t_{\\text{CFL}} = \\Delta x / \\sqrt{E / \\rho}$, halving $\\Delta x$ contributes a factor of $1/2$ and replacing $E$ with $4E$ doubles the denominator $\\sqrt{E/\\rho}$, contributing another factor of $1/2$. Together they cut $\\Delta t_{\\text{CFL}}$ by `4x`, requiring `4x` as many explicit timesteps."
      },
      takeaway:
        "Explicit elastodynamics is speed-limited by the acoustic CFL wave transit time across the smallest element, unlike implicit Newton solvers.",
      whyExplanation:
        "You just refuted the mild-inaccuracy claim by reproducing an explicit CFL numerical blowup. Real steel never gains energy spontaneously; once $\\omega_{\\max}\\Delta t > 2$ ($\\Delta t > \\Delta x / c_{\\text{wave}}$), central difference's characteristic root leaves the unit circle ($|\\zeta| > 1$) and multiplies the highest alternating mesh mode exponentially every tick.\n\nThe engineering tradeoff is sharp: explicit crash codes enjoy cheap $O(N)$ microsecond steps with no matrix solves, whereas robotics engines like MuJoCo and Warp pay for coupled implicit solves to step stably at milliseconds.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Acoustic CFL Stability Bound",
        formula:
          "c_{\\text{wave}} = \\sqrt{\\frac{E}{\\rho}}, \\qquad \\Delta t \\le \\Delta t_{\\text{CFL}} = \\frac{\\Delta x}{c_{\\text{wave}}}",
        note: "Implicit complementarity engines bypass this acoustic CFL barrier by solving coupled linear or LCP systems at each step.",
        citations: ["todorov2012mujoco", "warp2022"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab31-q1",
      kicker: "Concept Check",
      title: "Quantifying Linearized Strain Error Under Pure Rotation",
      question:
        "A 2D steel square undergoes a pure rigid rotation of $\\theta = 60^\\circ$ ($\\cos 60^\\circ = 0.5$) with zero stretching ($F = R(60^\\circ)$). An engineer claims linearized strain $\\varepsilon_{\\text{lin}} = \\frac{1}{2}(F + F^T) - I$ only adds negligible numerical noise below `1%`. What do $\\|E\\|_F$ and $\\|\\varepsilon_{\\text{lin}}\\|_F$ actually evaluate to?",
      options: [
        "Both $\\|E\\|_F$ and $\\|\\varepsilon_{\\text{lin}}\\|_F$ equal `0.000`, because orthogonal rotations have determinant $J = 1$.",
        "Finite strain $\\|E\\|_F = 0.000$ exactly since $R^T R = I$, while linearized strain invents huge phantom compression $\\|\\varepsilon_{\\text{lin}}\\|_F = \\sqrt{2}(1 - 0.5) \\approx 0.707$.",
        "Finite strain grows to $\\|E\\|_F \\approx 0.707$ while linearized strain stays at `0.000` because its off-diagonal sine terms cancel.",
        "Both norms equal `0.500` because $\\cos 60^\\circ = 0.5$ enters both matrices identically."
      ],
      correctIndex: 1,
      hint: "For a 2D rotation matrix $R(\\theta)$ with diagonal entries $\\cos\\theta$ and opposite off-diagonals $\\pm\\sin\\theta$, what are $\\frac{1}{2}(R^T R - I)$ and $\\frac{1}{2}(R + R^T) - I$ at $\\theta = 60^\\circ$?",
      explanation:
        "Because $R^T R = I$, Green-Lagrange finite strain $E = \\frac{1}{2}(R^T R - I)$ vanishes identically. In $\\frac{1}{2}(R + R^T) - I$, the off-diagonal $\\pm\\sin 60^\\circ$ entries cancel while both diagonal entries equal $\\cos 60^\\circ - 1 = -0.5$, yielding a massive spurious compression norm $\\sqrt{(-0.5)^2 + (-0.5)^2} = \\sqrt{2}/2 \\approx 0.707$.",
      presetPatch: { mode: "continuum", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: false },
      visibleLayers: ["patch"],
      camera: { scale: 1.1, nx: 0.48, ny: 0.52 }
    },
    {
      id: "lab31-q2",
      kicker: "Concept Check",
      title: "Hydrostatic Squeezing vs Deviatoric J2 Plasticity",
      question:
        "A solid steel block governed by $F = F_e F_p$ and $J_2$ plasticity is squeezed equally from all three directions in deep ocean water ($\\sigma_1 = \\sigma_2 = \\sigma_3 = -3\\sigma_y$), then brought back to the surface. A student predicts a severe permanent dent because $|\\sigma_1|$ reached `3x` the yield stress. Why does $F_p$ remain equal to $I$?",
      options: [
        "Because compressive normal stresses can never cross the von Mises yield boundary in any loading mode.",
        "Because unloading back to the surface always resets $F_p$ to $I$ regardless of loading history.",
        "Because uniform hydrostatic pressure has zero deviatoric stress ($\\mathbf{s} = \\mathbf{0}$, so $J_2 = 0$), keeping $\\sigma_{\\text{vM}} = 0 < \\sigma_y$ and triggering zero plastic slip.",
        "Because the volume-preserving constraint $\\det F_p = 1$ prevents elastic compression $F_e$ from occurring."
      ],
      correctIndex: 2,
      hint: "Subtract mean pressure $\\sigma_m = \\frac{1}{3}(\\sigma_1 + \\sigma_2 + \\sigma_3)$ from each principal stress: what remains in the deviatoric stress tensor $\\mathbf{s}$?",
      explanation:
        "When $\\sigma_1 = \\sigma_2 = \\sigma_3 = -3\\sigma_y$, mean stress equals $-3\\sigma_y$ and every entry of deviatoric stress $\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}$ is identically zero. With $\\sigma_{\\text{vM}} = \\sqrt{3J_2} = 0$, the stress stays strictly on the axis of the yield cylinder so $F_p = I$ and the elastic compression recovers completely.",
      presetPatch: { mode: "continuum", sigmaY: 36, mu: 0.45, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["patch", "yieldEllipse"],
      camera: { scale: 1.06, nx: 0.54, ny: 0.5 }
    },
    {
      id: "lab31-q3",
      kicker: "Concept Check",
      title: "Diagnosing a Signorini Complementarity Violation",
      question:
        "A robotics simulator uses a regularized contact model and outputs a block hovering `2 mm` above a rigid floor ($g = +2\\text{ mm}$) while the floor still exerts an upward reaction $\\lambda_n = 15\\text{ N}$. Which Signorini condition is violated, and what unphysical behavior does it represent?",
      options: [
        "Non-penetration ($g \\ge 0$) is violated because positive gap $g$ indicates deep floor overlap.",
        "Non-adhesion ($\\lambda_n \\ge 0$) is violated because upward normal force acts like tensile glue.",
        "Coulomb friction ($|\\lambda_t| \\le \\mu\\lambda_n$) is violated because normal force cannot exist without sideways slip.",
        "Complementarity ($g \\cdot \\lambda_n = 0$) is violated: the floor is pushing upward across open air with a nonzero action-at-a-distance artifact."
      ],
      correctIndex: 3,
      hint: "Check the three Signorini clauses ($g \\ge 0$, $\\lambda_n \\ge 0$, and $g \\cdot \\lambda_n = 0$) with $g = +2\\text{ mm}$ and $\\lambda_n = +15\\text{ N}$: which one fails?",
      explanation:
        "Both inequalities $g > 0$ and $\\lambda_n > 0$ hold individually, yet their product $g \\cdot \\lambda_n = 30\\text{ N}\\cdot\\text{mm} \\neq 0$ violates complementarity. Physically, an exact rigid contact cannot transmit normal force across an open clearance gap.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["contact"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
    },
    {
      id: "lab31-q4",
      kicker: "Concept Check",
      title: "Diagonal Pulling and Coupled Stick-to-Slip Thresholds",
      question:
        "A `100 N` steel block rests on a floor with $\\mu = 0.40$ while a robot pulls diagonally upward with vertical lift $F_y = +25\\text{ N}$ and horizontal force $F_x = 35\\text{ N}$. An intern checks $35 < 0.40 \\times 100 = 40\\text{ N}$ and predicts static **Stick**. What is the flaw in their calculation?",
      options: [
        "Upward lift reduces the floor normal reaction to $\\lambda_n = 100 - 25 = 75\\text{ N}$, capping static friction at $0.40 \\times 75 = 30\\text{ N} < 35\\text{ N}$, so the block actually enters **Slip**.",
        "Upward lift increases normal force to $\\lambda_n = 125\\text{ N}$, raising the static grip cap to `50 N`.",
        "Friction uses total applied force magnitude $\\sqrt{35^2 + 25^2}$ divided by weight rather than normal reaction $\\lambda_n$.",
        "Any upward lift $F_y > 0$ automatically causes **Lift-Off** ($\\lambda_n = 0$) regardless of block weight."
      ],
      correctIndex: 0,
      hint: "Before multiplying by $\\mu$, what is the actual upward normal reaction $\\lambda_n$ when `25 N` of upward lift partially supports the `100 N` weight?",
      explanation:
        "Vertical equilibrium gives $\\lambda_n = W - F_y = 100 - 25 = 75\\text{ N}$. The Coulomb cone therefore caps tangential grip at $\\mu\\lambda_n = 0.40 \\times 75 = 30\\text{ N}$, which is strictly smaller than the `35 N` sideways pull, driving the block into sliding **Slip**.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.4, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["contact"],
      camera: { scale: 1.14, nx: 0.48, ny: 0.56 }
    },
    {
      id: "lab31-q5",
      kicker: "Concept Check",
      title: "Global CFL Bottleneck From One Sliver Element",
      question:
        "In a `2`-million-element explicit car crash mesh, `99.9%` of steel triangles have edge length `5 mm`, but one poorly meshed sliver triangle near a bolt hole has edge length `0.5 mm`. Without mass scaling, how does that single sliver affect a standard global explicit central-difference run?",
      options: [
        "It barely affects runtime because one triangle accounts for less than `0.0001%` of total mesh stiffness.",
        "It shrinks the entire vehicle's global $\\Delta t_{\\text{CFL}} = \\min_e (L_e / c_e)$ by `10x`, multiplying total simulation compute cost roughly `10x`.",
        "It only forces smaller steps on the single sliver while the rest of the mesh continues safely at `10x` larger steps without subcycling.",
        "It raises acoustic wave speed $c_{\\text{wave}}$ tenfold throughout the entire car body."
      ],
      correctIndex: 1,
      hint: "Does a single global explicit timestep depend on the *average* element length or the *smallest* element length $\\min_e L_e$ across the mesh?",
      explanation:
        "Global explicit stability requires $\\Delta t \\le \\min_e (L_e / c_e)$ so no single element amplifies exponentially. One `0.5 mm` sliver shrinks the global timestep by `10x`, which is why crash engineers enforce strict mesh quality checks or selective mass scaling on tiny slivers.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.5, dtRatio: 0.85, showGhost: true },
      visibleLayers: ["contact", "cfl"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "Deformation Gradient, Polar Decomposition & Element Inversion",
      category: "theory",
      markdown:
        "The deformation gradient $F = \\partial \\mathbf{x} / \\partial \\mathbf{X}$ maps infinitesimal reference vectors $d\\mathbf{X}$ to $d\\mathbf{x} = F\\,d\\mathbf{X}$ [@simo1998]. Whenever $J = \\det F > 0$, polar decomposition factors $F = R U$ uniquely into a rigid rotation $R \\in SO(d)$ and symmetric positive-definite right stretch $U = (F^T F)^{1/2}$. In large-deformation FEM, an aggressive Newton step can accidentally invert an element ($J \\le 0$), making standard Neo-Hookean $\\ln J$ energy undefined unless invertible SVD clamping or line-search barriers are used.",
      formula: "F = \\frac{\\partial \\mathbf{x}}{\\partial \\mathbf{X}} = R U, \\qquad J = \\det(F) = \\det(U) > 0",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-2-strain",
      slideId: "intro-2-strain-invariance",
      title: "Frame Indifference of Green-Lagrange vs Linearized Strain",
      category: "theory",
      markdown:
        "Material frame indifference (objectivity) requires any strain energy $\\Psi(F)$ to satisfy $\\Psi(Q F) = \\Psi(F)$ for every rigid rotation $Q \\in SO(d)$ [@simo1998]. Because the right Cauchy-Green tensor $C = F^T F = U^2$ satisfies $(QF)^T(QF) = F^T Q^T Q F = F^T F$, Green-Lagrange strain $E = \\frac{1}{2}(C - I)$ is strictly objective. Linearized strain $\\varepsilon_{\\text{lin}} = \\frac{1}{2}(F + F^T) - I$ omits the quadratic term $\\frac{1}{2}\\nabla\\mathbf{u}^T\\nabla\\mathbf{u}$, producing spurious compression $\\|\\varepsilon_{\\text{lin}}\\|_F = \\sqrt{2}(1 - \\cos\\theta)$ under pure rotation.",
      formula: "E = \\frac{1}{2}(F^T F - I) = \\varepsilon_{\\text{lin}} + \\frac{1}{2}(\\nabla \\mathbf{u})^T(\\nabla \\mathbf{u})",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-3-plasticity",
      slideId: "intro-3-plasticity",
      title: "Multiplicative Kröner-Lee Decomposition & Neo-Hookean Elasticity",
      category: "theory",
      markdown:
        "Large-strain metal plasticity replaces additive strain splitting with the Kröner-Lee multiplicative decomposition $F = F_e F_p$ [@simo1998]. Here $F_p$ maps the rest body into a stress-free intermediate configuration produced by dislocation slip, while $F_e$ applies reversible hyperelastic stretch governed by a compressible Neo-Hookean strain energy density $\\Psi(F_e)$. In plane stress, the von Mises yield condition forms a tilted ellipse $\\sigma_1^2 - \\sigma_1\\sigma_2 + \\sigma_2^2 = \\sigma_y^2$ whose major axis aligns with equal biaxial tension/compression $\\sigma_1 = \\sigma_2$.",
      formula: "F = F_e F_p, \\qquad \\sigma_1^2 - \\sigma_1\\sigma_2 + \\sigma_2^2 \\le \\sigma_y^2",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-4-radial-return",
      slideId: "intro-4-radial-return",
      title: "Deviatoric J2 Invariant and Exact Radial Return Mapping",
      category: "theory",
      markdown:
        "Splitting Cauchy stress into hydrostatic pressure $p = -\\frac{1}{3}\\operatorname{tr}(\\boldsymbol{\\sigma})$ and deviatoric stress $\\mathbf{s} = \\boldsymbol{\\sigma} + p\\mathbf{I}$ isolates distortion from volume change [@simo1998]. For isotropic $J_2$ plasticity, the associative flow rule points strictly along the radial normal $\\mathbf{n} = \\mathbf{s}^{\\text{trial}} / \\|\\mathbf{s}^{\\text{trial}}\\|_F$. Consequently, the closest-point projection reduces to closed-form scalar scaling of $\\mathbf{s}^{\\text{trial}}$ back to the yield cylinder while keeping $\\operatorname{tr}(\\mathbf{s}) = 0$ and $\\det F_p = 1$.",
      formula: "\\mathbf{s}_{n+1} = \\left(1 - \\frac{2\\mu\\,\\Delta\\gamma}{\\|\\mathbf{s}^{\\text{trial}}\\|_F}\\right)\\mathbf{s}^{\\text{trial}}, \\qquad \\det(F_p) = 1",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-5-contact-cone",
      slideId: "intro-5-contact-cone",
      title: "Signorini-Coulomb Complementarity and Maximal Dissipation",
      category: "theory",
      markdown:
        "Rigid unilateral contact combines the Signorini linear complementarity law $0 \\le g \\perp \\lambda_n \\ge 0$ with Coulomb's second-order friction cone $\\|\\boldsymbol{\\lambda}_t\\| \\le \\mu\\lambda_n$ [@acary2008]. During sliding, the tangential force maximizes frictional dissipation by opposing relative slip velocity $\\dot{\\mathbf{u}}_t$ directly on the cone boundary. Because the friction cone radius scales with normal load $\\lambda_n$, coupled 3D frictional contact forms a Nonlinear Complementarity Problem (NCP) that is generally non-associative.",
      formula: "0 \\le g \\perp \\lambda_n \\ge 0, \\qquad \\|\\boldsymbol{\\lambda}_t\\| \\le \\mu\\lambda_n, \\qquad \\dot{\\mathbf{u}}_t (\\mu\\lambda_n - \\|\\boldsymbol{\\lambda}_t\\|) = 0",
      citations: ["acary2008"]
    },
    {
      id: "dd-intro-6-cfl-speed",
      slideId: "intro-6-cfl-speed",
      title: "Acoustic Wave Speed, Explicit Crash Codes & Implicit Robotics Engines",
      category: "systems",
      markdown:
        "In 1D linear elastodynamics $\\rho u_{tt} = E u_{xx}$, longitudinal compression waves propagate at $c_{\\text{wave}} = \\sqrt{E/\\rho} \\approx 5170\\text{ m/s}$ in steel. Explicit central-difference codes such as OpenRadioss avoid global matrix factorizations per step, making each microsecond tick tiny and trivially parallel on GPUs, at the cost of strict $\\Delta t \\le \\Delta x / c_{\\text{wave}}$ limits. Robotics engines like MuJoCo [@todorov2012mujoco] and NVIDIA Warp [@warp2022] amortize coupled Newton or PGS solves to run stably at `1` to `5 ms` timesteps.",
      formula: "c_{\\text{wave}} = \\sqrt{\\frac{E}{\\rho}}, \\qquad \\Delta t_{\\text{CFL}} = \\frac{\\Delta x}{c_{\\text{wave}}}",
      citations: ["todorov2012mujoco", "warp2022"]
    },
    {
      id: "dd-step-1-finite-strain",
      slideId: "finite-strain",
      title: "Why Corotational and Nonlinear FEM Replace Linearized Strain",
      category: "architecture",
      markdown:
        "Linear elasticity assumes displacements and rotations are infinitesimally small so stiffness matrices remain constant. Once a beam or soft robot bends past `10°`, linearized strain injects artificial isotropic swelling proportional to $1 - \\cos\\theta$, corrupting both forces and buckling loads [@simo1998]. Modern physics engines avoid this artifact by using either full Green-Lagrange / Neo-Hookean hyperelasticity or corotational polar-extracted frames $F = R U$ on every finite element.",
      formula: "\\|\\varepsilon_{\\text{lin}}(R(\\theta))\\|_F = \\sqrt{2}\\,(1 - \\cos\\theta), \\qquad \\|E(R(\\theta))\\|_F = 0",
      citations: ["simo1998"]
    },
    {
      id: "dd-bridge-1-yield",
      slideId: "bridge-strain-to-yield",
      title: "Plane-Stress Yield Ellipse vs 3D Haigh-Westergaard Cylinder",
      category: "theory",
      markdown:
        "In 3D principal stress space $(\\sigma_1, \\sigma_2, \\sigma_3)$, the von Mises surface is an infinite circular cylinder centered along the hydrostatic axis $\\sigma_1 = \\sigma_2 = \\sigma_3$ [@simo1998]. Intersecting that cylinder with the plane-stress plane $\\sigma_3 = 0$ produces the `45°`-tilted ellipse on screen. Notice the subtlety compared to Tresca's inscribed hexagon: von Mises is $C^\\infty$-smooth with a unique radial normal everywhere, avoiding the non-differentiable corner edges of Tresca during implicit return mapping.",
      formula: "\\frac{1}{2}\\Big[(\\sigma_1 - \\sigma_2)^2 + (\\sigma_2 - \\sigma_3)^2 + (\\sigma_3 - \\sigma_1)^2\\Big] = \\sigma_y^2",
      citations: ["simo1998"]
    },
    {
      id: "dd-step-2-von-mises",
      slideId: "von-mises",
      title: "Logarithmic Strain Space and Consistent Algorithmic Tangents",
      category: "theory",
      markdown:
        "In multiplicative plasticity $F = F_e F_p$, computing the elastic trial left Cauchy-Green tensor $b_e^{\\text{trial}} = F_e^{\\text{trial}}(F_e^{\\text{trial}})^T$ and taking its principal logarithms $\\varepsilon_e = \\frac{1}{2}\\ln b_e$ converts nonlinear return mapping into the exact same closed-form radial update as small-strain plasticity [@simo1998]. Differentiating that discrete return-mapping operator yields the consistent elastoplastic tangent modulus needed for quadratic Newton-Raphson convergence in implicit FEM.",
      formula: "\\varepsilon_{e,i} = \\ln(\\lambda_{e,i}), \\qquad \\Delta\\gamma = \\frac{f^{\\text{trial}}}{2\\mu}",
      citations: ["simo1998"]
    },
    {
      id: "dd-bridge-2-contact",
      slideId: "bridge-yield-to-contact",
      title: "Active-Set Switching, Normal Cones, and Painlevé Pathologies",
      category: "theory",
      markdown:
        "Unilateral contact forces belong to the convex normal cone of the feasible non-penetration set $g(\\mathbf{q}) \\ge 0$ [@acary2008]. Whenever a body lands ($g \\to 0^+$) or breaks free from static friction ($|\\lambda_t| \\to \\mu\\lambda_n$), the active constraint set jumps discretely, creating velocity jumps and non-differentiable trajectory kinks. Worse, under high friction and grazing rod geometry, exact rigid Coulomb equations admit **Painlevé paradoxes** where continuous-time acceleration has no solution or multiple solutions unless impulsive jamming or compliance is introduced.",
      formula: "-\\lambda_n \\in N_{\\mathbb{R}_+}(g), \\qquad \\lambda_t \\in \\arg\\max_{|z| \\le \\mu\\lambda_n} (-z\\,\\dot{u}_t)",
      citations: ["acary2008"]
    },
    {
      id: "dd-step-3-signorini",
      slideId: "signorini-coulomb",
      title: "LCP, Cone Complementarity, and Convexified Friction Solvers",
      category: "systems",
      markdown:
        "Discretizing Signorini-Coulomb contact at velocity level leads to a mixed Linear or Second-Order Cone Complementarity Problem over the Delassus inverse-mass matrix $W = J M^{-1} J^T$ [@acary2008]. Because exact non-associative Coulomb friction can have non-unique solutions (Painlevé paradoxes), robotics engines like MuJoCo [@todorov2012mujoco] often relax the problem into a strictly convex quadratic or conic program with guaranteed unique impulses and fast GPU convergence.",
      formula: "W\\boldsymbol{\\lambda} + \\mathbf{b} = \\mathbf{u}^+, \\qquad \\boldsymbol{\\lambda} \\in \\mathcal{K}_\\mu",
      citations: ["acary2008", "todorov2012mujoco"]
    },
    {
      id: "dd-bridge-3-cfl",
      slideId: "bridge-contact-to-cfl",
      title: "Lumped Mass Matrices and Mass Scaling in Crash FEA",
      category: "systems",
      markdown:
        "Explicit structural solvers diagonalize the mass matrix via nodal lumping so accelerations compute in $O(N)$ without inverting any matrix [@warp2022]. However, a single tiny sliver triangle in a dirty CAD mesh can shrink $\\Delta t_{\\text{CFL}}$ for the entire car by `10x`. Crash engineers carefully apply selective mass scaling (artificially raising $\\rho$ on the tiniest elements only) while auditing total added mass so momentum and kinetic energy stay accurate.",
      formula: "\\Delta t_{\\text{crit}} = \\min_{e} \\frac{L_e}{c_e} = \\min_{e} L_e\\sqrt{\\frac{\\rho_e}{E_e}}",
      citations: ["warp2022", "todorov2012mujoco"]
    },
    {
      id: "dd-step-4-cfl",
      slideId: "cfl-vs-implicit",
      title: "Von Neumann Amplification Factor of Central Difference",
      category: "theory",
      markdown:
        "Applying central difference $u^{n+1} - 2u^n + u^{n-1} = -(\\omega\\Delta t)^2 u^n$ to the highest discrete vibration mode $\\omega_{\\max}$ yields characteristic roots $\\zeta = (1 - \\frac{1}{2}\\omega^2\\Delta t^2) \\pm \\sqrt{(\\frac{1}{2}\\omega^2\\Delta t^2 - 1)^2 - 1}$. While $\\omega_{\\max}\\Delta t \\le 2$, both roots lie cleanly on the unit circle ($|\\zeta| = 1$, zero artificial damping). Once $\\omega_{\\max}\\Delta t > 2$, one real root exits $|\\zeta| > 1$ and grows exponentially every step [@todorov2012mujoco; @warp2022].",
      formula: "\\zeta^2 - \\big(2 - \\omega^2\\Delta t^2\\big)\\zeta + 1 = 0 \\implies |\\zeta| = 1 \\iff \\omega\\Delta t \\le 2",
      citations: ["todorov2012mujoco", "warp2022"]
    }
  ]
};
