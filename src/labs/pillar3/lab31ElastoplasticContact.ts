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
      body: "Imagine rotating a square rubber eraser on a desk without squeezing it, and then bending a steel paperclip until it stays permanently bent. In solid mechanics, every physical material must distinguish effortless rigid turning from real internal stretching. On screen, the blue `4×4` deformable block sits over its dashed gray rest square. Each original point $X$ in the undeformed shape moves to a new position $x$ in the deformed shape.\n\nWe summarize that local stretching and turning with the **deformation gradient** $F = \\partial x / \\partial X$, a small `2×2` matrix that tracks how tiny material arrows stretch and rotate. Its determinant $J = \\det(F)$ measures the local **area ratio**: $J = 1$ means unchanged area, $J < 1$ means compression, and $J > 1$ means expansion. Getting this basic distinction right is the starting point for every reliable structural simulation, and next we see how mathematical strain measures either respect or break rigid rotation.",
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
      body: "Slide 1 introduced the deformation gradient $F$ to map rest points to deformed points. Now we need a **strain** measure that equals zero whenever a solid merely rotates in space, because real spinning steel stores zero elastic energy. **Green-Lagrange finite strain** $E = \\frac{1}{2}(F^T F - I)$ solves this cleanly by comparing squared edge lengths after deformation against squared rest lengths. Because any pure rotation $F = R$ preserves every length ($R^T R = I$), $E$ stays identically zero at every angle.\n\nWhy does this matter so much in engineering software? Older small-angle formulas use **linearized strain** $\\varepsilon_{\\text{lin}} = \\frac{1}{2}(F + F^T) - I$, which drops quadratic rotation terms to simplify algebra. When the block rotates rigidly, the overall matrix size $\\|\\varepsilon_{\\text{lin}}\\|_F$ (the square root of the sum of squared entries) balloons into fake compression. That phantom stress is a purely **numerical approximation artifact**, not real physics. Next, we keep true strain $E$ and ask what happens when stretching grows strong enough to bend metal permanently.",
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
      body: "Slide 2 separated true deformation from harmless rigid spin. Pull a steel bracket gently and it springs back cleanly, but bend it hard and it stays dented forever. To capture both behaviors, continuum mechanics splits total deformation into a product $F = F_e F_p$. Here $F_p$ stores the **permanent plastic dent** locked into the metal crystal lattice, while $F_e$ tracks the **reversible elastic stretch** that still wants to spring back like a rubber band.\n\nOn the right panel, the plot maps **principal stresses** $(\\sigma_1, \\sigma_2)$ measured in **megapascals** (`MPa`, newtons of force per square millimeter) along the block's two perpendicular stretch directions. Equal squeezing from all sides ($\\sigma_1 = \\sigma_2$) stays along the diagonal inside the purple **von Mises yield ellipse**, where the metal remains safely elastic. Pushing outward in shear crosses that purple boundary at the material's **yield strength** $\\sigma_y$, turning the block orange and updating $F_p$. Next, we see how solvers pull an overshooting stress back onto that ellipse.",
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
      body: "Slide 3 showed that uniform all-around squeezing sits safely inside the yield ellipse. A steel submarine hull at the bottom of the ocean feels huge uniform water pressure without bending, because crystal planes slip only under shape-changing shear. We isolate that shape-changing part as **deviatoric stress** $\\mathbf{s}$, obtained by subtracting the average pressure from total stress. Its overall magnitude is tracked by the second deviatoric invariant $J_2 = \\frac{1}{2}\\mathbf{s}:\\mathbf{s}$ (half the sum of squared entries of $\\mathbf{s}$), giving the **von Mises equivalent stress** $\\sigma_{\\text{vM}} = \\sqrt{3 J_2}$.\n\nDuring a simulation step, the solver first guesses a purely elastic **trial stress**. Whenever that trial overshoots $\\sigma_y$, an algorithm called $J_2$ **radial return** scales $\\mathbf{s}$ straight back onto the purple yield boundary and absorbs the excess stretch into $F_p$. Because metal atoms slide past each other without packing closer, plastic flow preserves volume ($\\det F_p = 1$). Open the **Inspector** to view the stress versus true strain $\\ln(\\lambda_1)$ loop and test **Unload (F = R)**, and next we move from inside a solid to surfaces colliding with a floor.",
      callout: "Radial return pulls overshooting trial stress back onto the purple ellipse while keeping permanent plastic slip volume-preserving ($\\det F_p = 1$).",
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
      body: "Slides 1 through 4 followed stresses inside a single block. Real machines also push, grip, and slide against rigid walls and floors, where forces switch sharply between open air, static stick, and sliding slip. On screen, a steel block rests on a rigid floor under gravity and an applied push arrow. Two classical physical laws govern this interface without any smooth spring fudge.\n\nFirst, **Signorini complementarity** enforces three simple rules together: the clearance gap stays non-negative ($g \\ge 0$), the floor can only push upward and never pull like glue ($\\lambda_n \\ge 0$), and upward push acts only when the gap is closed ($g \\cdot \\lambda_n = 0$). Second, **Coulomb friction** limits sideways grip to $|\\lambda_t| \\le \\mu \\lambda_n$, where the **friction coefficient** $\\mu$ is near `0.1` on ice, `0.4` on steel, and `0.9` on rubber. The shaded wedge below the floor draws the **friction cone** around the upward floor reaction arrow: green stays stuck inside the cone, while orange pins to the cone edge and slips. Next, we see how fast sound waves inside steel restrict how far a computer can step in time.",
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
      body: "Slide 5 described contact forces at one instant, but simulating a crash or impact requires marching a whole mesh forward in time. Strike a real steel bar with a hammer and a compression sound wave races through it at acoustic speed $c_{\\text{wave}} = \\sqrt{E / \\rho}$, where $E$ is Young's stiffness modulus (`210 GPa`) and $\\rho$ is mass density (`7,850 kg/m³`). That gives roughly `5,170 m/s`, crossing a `5 mm` mesh cell in less than one microsecond.\n\nAn **explicit central-difference** time stepper updates each mesh node using only its immediate neighbors from the previous tick, which avoids expensive matrix solves. However, the **Courant-Friedrichs-Lewy (CFL) limit** requires the timestep $\\Delta t$ to stay below the wave crossing time $\\Delta t_{\\text{CFL}} = \\Delta x / c_{\\text{wave}}$. Crossing `1.00x` triggers a **purely numerical explosion** on the three-node bar, whereas implicit **Linear Complementarity Problem (LCP)** solvers couple all contacts together to take much larger stable steps. Next, you will take the controls across all four mechanics experiments.",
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
      body: "We begin the live experiments by verifying the core geometric insight from Slide 2: spinning a real steel block in empty space creates **zero physical stretch and zero stress**. Any faithful strain formula must agree with that physical fact regardless of how far the part turns.\n\nGreen-Lagrange finite strain $E = \\frac{1}{2}(F^T F - I)$ cancels pure rotations identically because $R^T R = I$. By contrast, a nonzero linearized readout $\\|\\varepsilon_{\\text{lin}}\\|$ is a **small-angle math approximation artifact** that makes naive linear finite-element parts appear to shrink and build phantom stress when rotated. Turn the blue block cleanly inside its dashed gray rest outline and watch both strain norms respond.",
      tryPrompt:
        "Spin the block through a large rigid rotation using the purple orbit handle without stretching it, and compare finite strain $\\|E\\|$ against linearized strain $\\|\\varepsilon_{\\text{lin}}\\|$.",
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
        prompt: "Produce a large rigid rotation with negligible finite strain so linearized strain clearly diverges from true stretch.",
        hint: "Drag only the purple orbit handle well past an eighth of a full turn while leaving the block unstretched.",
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
        "You just confirmed frame invariance directly on the deformable grid. Rotating the block without changing edge lengths kept $F^T F = I$ and held $\\|E\\|$ at zero, while dropping quadratic terms in $\\varepsilon_{\\text{lin}}$ fabricated fake diagonal shrinkage. Nonlinear structural and robotics solvers rely on finite strain so freely tumbling beams or robot links never explode with imaginary stresses.",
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
          body: "Step 1 isolated true geometric stretch $E$ from rigid spin. Now the right panel opens the **von Mises yield ellipse** plotted in principal stresses $(\\sigma_1, \\sigma_2)$, which are the two perpendicular tension or compression values acting along the block's main stretch axes. As long as the stress dot stays inside the purple ellipse, the metal acts like a reversible spring.\n\nWhen heavy stretching or shearing pushes the tentative elastic **trial stress** past yield strength $\\sigma_y$, $J_2$ radial return scales the shape-changing deviatoric stress $\\mathbf{s}$ straight back onto the boundary. That excess stretch transfers permanently into the plastic factor $F_p$ while preserving material volume ($\\det F_p = 1$). After yielding in the next step, open the Inspector and click **Unload (F = R)** to see the elastic spring relax while the purple dent remains.",
          callout: "Watch the stress dot exit the purple $(\\sigma_1, \\sigma_2)$ ellipse, then click Unload in the Inspector to prove the plastic dent stays behind.",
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
      body: "Now that true stretch is cleanly separated from rotation, we test the exact boundary where ductile metal stops springing back. Inside the purple von Mises yield ellipse on the right, stretching stores reversible elastic energy in $F_e$. Once deviatoric distortion pushes the dot onto the boundary, the crystal lattice slips permanently and records a new stress-free reference shape inside $F_p$.\n\nDeform the block outward with the orange corner handle (or weaken the material's yield threshold) until the block yields and accumulates a clear permanent plastic dent shown by the purple dashed ghost. Afterwards, try **Unload (F = R)** inside the Inspector to watch elastic recovery stop at the dented shape.",
      tryPrompt:
        "Stretch and shear the block past its elastic limit to lock in a measurable permanent plastic dent, then test **Unload (F = R)** in the Inspector.",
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
        prompt: "Drive the stress state outside the purple von Mises yield ellipse until measurable permanent plastic strain accumulates.",
        hint: "Pull the orange corner handle outward to stretch and shear the grid, or lower the yield strength slider so the stress dot reaches the purple boundary.",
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
        "You just solved a nonlinear elastoplastic return-mapping update. Crossing the purple boundary shifted the stress-free intermediate configuration $F_p$, proving that ductile deformation depends on past loading history rather than current stretch alone. Crash and forming codes track $F_p$ at every quadrature point so bent steel stays dented after impact instead of bouncing back like rubber.",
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
          body: "Steps 1 and 2 tracked forces inside a single continuous block using strain $E$ and plasticity $F = F_e F_p$. Real mechanical parts also collide with rigid floors, tools, and barriers where boundary forces switch abruptly between open air, static stick, and sliding slip.\n\nSignorini complementarity enforces a non-negative clearance gap ($g \\ge 0$) and a non-adhesive upward normal push ($\\lambda_n \\ge 0$) that acts only when the gap is zero ($g \\cdot \\lambda_n = 0$). Alongside that vertical push, Coulomb friction caps sideways resistance inside the shaded cone $|\\lambda_t| \\le \\mu \\lambda_n$, drawn around the upward floor reaction arrow. Next, you will push the block right across that stick-to-slip boundary.",
          callout: "When sideways push exceeds $\\mu \\lambda_n$, the upward floor reaction pins to the cone wall and the block accelerates sideways.",
          presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
          visibleLayers: ["contact"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
        }
      ],
      body: "Moving from internal material yielding to external surface contact, we now explore the sharp boundary between sticking and sliding. The steel block presses downward onto the floor, which pushes back upward with normal force $\\lambda_n$ while opposing sideways motion up to the Coulomb cap $\\mu \\lambda_n$.\n\nWhile the applied lateral push stays inside that cap, the green upward floor reaction remains comfortably inside the shaded wedge and the block sits still. Increase the lateral push with the black force arrow, or reduce surface grip using the friction control, until the reaction hits the cone wall, turns orange, and drives the block into sliding slip.",
      tryPrompt:
        "Adjust the applied force arrow or surface friction until static grip saturates on the Coulomb cone boundary and the block begins to slip.",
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
        prompt: "Transition the resting block from static stick into active sliding along the Coulomb friction cone boundary.",
        hint: "Drag the force tip farther sideways so the upward floor reaction hits the cone wall, or make the floor more slippery with the friction coefficient slider.",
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
        "You just triggered the exact stick-to-slip mode switch of Signorini-Coulomb contact. Saturating tangential resistance at $\\mu \\lambda_n$ left an unbalanced horizontal force that set the block sliding, illustrating why solid contact is inherently nonsmooth. In Lab 3.2, we will see how these abrupt regime switches break naive gradient descent across corners.",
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
      body: "Contact laws give instantaneous forces, yet advancing a stiff elastic mesh forward in time hits the acoustic **Courant-Friedrichs-Lewy (CFL)** stability ceiling. Whenever an explicit timestep outruns the time a sound wave takes to cross a single element ($\\Delta t_{\\text{CFL}} = \\Delta x / \\sqrt{E / \\rho}$), the highest mesh vibration mode multiplies wildly every tick.\n\nRemember that real steel never explodes on its own; this runaway oscillation is a **purely numerical instability** of explicit stepping. Raise the explicit step ratio across the stability limit on the CFL card, watch the three-node wave bar destabilize into red blowup, and then answer the Concept Check.",
      tryPrompt:
        "Push the explicit timestep past the acoustic CFL stability boundary until the three-node wave bar turns red and blows up, then answer the Concept Check.",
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
        prompt: "Cross the acoustic CFL stability boundary so the explicit three-node wave bar amplifies into numerical blowup.",
        hint: "Slide the explicit step ratio beyond the vertical critical mark on the CFL bar and let the simulation tick until the bar amplitude turns red.",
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
          "An automotive crash team refines a steel bumper mesh down to `5 mm` elements and runs an explicit central-difference solver. Why does the solver force sub-microsecond timesteps?",
        options: [
          "Plastic yield surfaces cannot be evaluated unless timesteps stay below one microsecond.",
          "Explicit stepping is stability-bounded by the acoustic wave transit time $\\Delta x / \\sqrt{E / \\rho}$ across the smallest stiff element.",
          "Signorini complementarity forbids any contact solver from stepping faster than one millisecond.",
          "Steel density drops to zero whenever stress waves exceed `100 Hz`."
        ],
        correctIndex: 1,
        hint: "Compute how fast a longitudinal wave travels in stiff steel and how quickly it crosses a `5 mm` element.",
        explanation:
          "In stiff steel ($E = 210\\text{ GPa}$, $\\rho = 7850\\text{ kg/m}^3$), acoustic waves travel near `5,170 m/s`, crossing `5 mm` in under `1` microsecond. Explicit central difference must step below $\\Delta x / c_{\\text{wave}}$ to stay stable, whereas implicit Newton and LCP solvers couple nodes to step safely larger."
      },
      takeaway:
        "Explicit elastodynamics is speed-limited by the acoustic CFL wave transit time across the smallest element, unlike implicit Newton solvers.",
      whyExplanation:
        "You just reproduced an explicit CFL numerical blowup on a three-node steel bar. Because central difference passes force information only one element per tick, stepping faster than the acoustic transit time feeds energy into the highest checkerboard frequency every step. This ceiling explains why crash codes choose explicit microsecond steps while robotics engines like MuJoCo and Warp use implicit solvers for millisecond control loops.",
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
      title: "Pure Rotation Under Finite vs Linearized Strain",
      question:
        "A robot arm swings a rigid steel link by `60°` without stretching or bending it ($F = R$). How do Green-Lagrange finite strain $E$ and linearized strain $\\varepsilon_{\\text{lin}}$ behave?",
      options: [
        "Both $E$ and $\\varepsilon_{\\text{lin}}$ grow identically with rotation angle $\\theta$.",
        "Finite strain $E$ stays strictly zero because $R^T R = I$, while linearized $\\varepsilon_{\\text{lin}}$ invents phantom compression.",
        "Finite strain $E$ diverges toward infinity while $\\varepsilon_{\\text{lin}}$ stays exactly zero.",
        "Both become negative because rigid rotation physically shrinks material volume."
      ],
      correctIndex: 1,
      hint: "Substitute an orthogonal rotation matrix $F = R$ satisfying $R^T R = I$ into $E = \\frac{1}{2}(F^T F - I)$.",
      explanation:
        "Green-Lagrange strain depends on $F^T F$, which cancels rigid rotations identically, whereas linearized strain $\\frac{1}{2}(F + F^T) - I$ drops quadratic rotation terms and creates an unphysical compression artifact.",
      presetPatch: { mode: "continuum", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: false },
      visibleLayers: ["patch"],
      camera: { scale: 1.1, nx: 0.48, ny: 0.52 }
    },
    {
      id: "lab31-q2",
      kicker: "Concept Check",
      title: "Multiplicative Elastoplasticity and Unloading",
      question:
        "A steel bracket modeled with $F = F_e F_p$ and $J_2$ radial return is bent well past its yield limit $\\sigma_y$ and then released completely. What happens when the external load drops to zero?",
      options: [
        "The plastic factor $F_p$ automatically resets to the identity matrix so the bracket snaps straight.",
        "The bracket expands endlessly because radial return injects elastic energy.",
        "Only the elastic stretch $F_e$ relaxes back, leaving a permanent plastic dent recorded in $F_p$ with $\\det F_p = 1$.",
        "The yield strength $\\sigma_y$ drops permanently to zero megapascals."
      ],
      correctIndex: 2,
      hint: "Distinguish the reversible spring factor $F_e$ from the history-dependent lattice slip factor $F_p$.",
      explanation:
        "Once deviatoric stress crosses the von Mises yield cylinder, $J_2$ radial return updates $F_p$ permanently in a volume-preserving way. Unloading removes elastic stretch $F_e$, leaving the permanent dent behind.",
      presetPatch: { mode: "continuum", sigmaY: 36, mu: 0.45, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["patch", "yieldEllipse"],
      camera: { scale: 1.06, nx: 0.54, ny: 0.5 }
    },
    {
      id: "lab31-q3",
      kicker: "Concept Check",
      title: "Signorini Non-Penetration Complementarity",
      question:
        "What exact physical interface rules does Signorini complementarity ($g \\ge 0$, $\\lambda_n \\ge 0$, and $g \\cdot \\lambda_n = 0$) enforce between a block and a rigid floor?",
      options: [
        "The block and floor remain glued together with tensile force whenever they touch.",
        "Upward normal force grows smoothly in proportion to how deeply the block sinks inside the floor.",
        "The friction coefficient $\\mu$ must equal `1.0` at every active contact point.",
        "No overlap ($g \\ge 0$), no adhesive pulling ($\\lambda_n \\ge 0$), and upward push acts only when the gap is closed ($g = 0$)."
      ],
      correctIndex: 3,
      hint: "Check each piece separately: gap sign, normal push direction, and what a zero product requires.",
      explanation:
        "Complementarity forbids interpenetration and glue-like tension: if the block is airborne ($g > 0$), normal force $\\lambda_n$ must vanish; if the floor pushes upward ($\\lambda_n > 0$), the clearance gap $g$ must be identically zero.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.45, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["contact"],
      camera: { scale: 1.12, nx: 0.48, ny: 0.56 }
    },
    {
      id: "lab31-q4",
      kicker: "Concept Check",
      title: "Stick-to-Slip Boundary in the Coulomb Cone",
      question:
        "A steel block presses onto a rigid floor with upward normal reaction $\\lambda_n = 100\\text{ N}$ and friction coefficient $\\mu = 0.40$. At what horizontal push magnitude does static stick break into sliding slip?",
      options: [
        "Above `40 N`, where sideways demand reaches the Coulomb cone wall $|\\lambda_t| = \\mu \\lambda_n$.",
        "At `250 N`, because friction divides normal force rather than multiplying it.",
        "At any nonzero push above `0 N`, because Signorini contact forbids static grip.",
        "Only above `100 N`, regardless of the surface friction coefficient $\\mu$."
      ],
      correctIndex: 0,
      hint: "Evaluate the maximum tangential friction force $|\\lambda_t| \\le \\mu \\lambda_n$ with the given numbers.",
      explanation:
        "Static friction can match sideways pushes up to $\\mu \\lambda_n = 0.40 \\times 100 = 40\\text{ N}$. Beyond `40 N`, tangential reaction saturates on the cone boundary and the block accelerates sideways.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.4, dtRatio: 0.65, showGhost: true },
      visibleLayers: ["contact"],
      camera: { scale: 1.14, nx: 0.48, ny: 0.56 }
    },
    {
      id: "lab31-q5",
      kicker: "Concept Check",
      title: "Acoustic CFL Timestep Scaling Under Mesh Refinement",
      question:
        "An engineer refines a steel crash mesh so the smallest element length $\\Delta x$ is cut in half while Young's modulus $E$ and density $\\rho$ stay fixed. How does the explicit CFL limit $\\Delta t_{\\text{CFL}}$ change?",
      options: [
        "It doubles because smaller finite elements vibrate at lower frequencies.",
        "It cuts in half because $\\Delta t_{\\text{CFL}} = \\Delta x / \\sqrt{E / \\rho}$ scales linearly with $\\Delta x$.",
        "It stays unchanged because acoustic wave speed depends only on total vehicle mass.",
        "It drops by a factor of four because sound speed doubles inside smaller cells."
      ],
      correctIndex: 1,
      hint: "Keep wave speed $c_{\\text{wave}} = \\sqrt{E / \\rho}$ fixed and inspect how $\\Delta x$ enters $\\Delta t_{\\text{CFL}} = \\Delta x / c_{\\text{wave}}$.",
      explanation:
        "Material wave speed $c_{\\text{wave}}$ is unchanged by meshing, so halving the smallest element size $\\Delta x$ cuts its wave crossing time in half and doubles the explicit steps needed for the same crash duration.",
      presetPatch: { mode: "contact", sigmaY: 48, mu: 0.5, dtRatio: 0.85, showGhost: true },
      visibleLayers: ["contact", "cfl"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideId: "intro-1-hook",
      title: "Deformation Gradient, Polar Decomposition & Volume Ratio",
      category: "theory",
      markdown:
        "The deformation gradient $F = \\partial \\mathbf{x} / \\partial \\mathbf{X}$ maps infinitesimal material vectors $d\\mathbf{X}$ in the reference configuration to $d\\mathbf{x} = F\\,d\\mathbf{X}$ in the deformed configuration [@simo1998]. By the polar decomposition theorem, any orientation-preserving $F$ ($J = \\det F > 0$) factors uniquely as $F = R U$, separating an orthogonal rigid rotation $R \\in SO(d)$ from a symmetric positive-definite right stretch tensor $U$. Physical non-interpenetration of continuum matter requires $J > 0$ everywhere.",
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
        "In full 3D principal stress space $(\\sigma_1, \\sigma_2, \\sigma_3)$, the von Mises surface is an infinite circular cylinder centered along the hydrostatic line $\\sigma_1 = \\sigma_2 = \\sigma_3$ [@simo1998]. Slicing that tilted cylinder with the plane-stress sheet $\\sigma_3 = 0$ produces the exact `45°`-tilted ellipse drawn on screen. Because the cylinder extends infinitely along the hydrostatic diagonal, pure isotropic pressure can never reach the yield boundary.",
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
      title: "Active-Set Switching and Nonsmooth Trajectory Kinks",
      category: "theory",
      markdown:
        "Unilateral contact forces belong to the normal cone of the feasible non-penetration set $g(\\mathbf{q}) \\ge 0$ [@acary2008]. Whenever a body lands ($g \\to 0^+$) or breaks free from static friction ($|\\lambda_t| \\to \\mu\\lambda_n$), the active constraint set jumps discretely. Consequently, contact-rich trajectories remain continuous in position yet exhibit velocity jumps at impacts and non-differentiable kinks in parameter sensitivity.",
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
