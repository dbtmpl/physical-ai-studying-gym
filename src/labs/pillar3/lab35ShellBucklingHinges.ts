import React from "react";
import {
  clamp,
  computeResponsiveTwoPanels,
  drawArrow,
  drawBadge,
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
  computeShellBuckling,
  computeWierzbickiCrush
} from "../../sim/solidSolversExt";
import type {
  DragHandle,
  HudMetric,
  LabDefinition,
  LabInspectorProps,
  LabParams,
  SafeRect
} from "../../types/lab";

const h = React.createElement;

export interface Lab35Sim {
  animPhase: number;
  lastShowRight: boolean;
}

const COLUMN_LENGTH_MM = 320;
const TUBE_LENGTH_MM = 240;
const STEEL_E_MPA = 210000;
const STEEL_NU = 0.3;
const STEEL_RHO = 7850;

function getLab35Geometry(safe: SafeRect, showRight = true) {
  const layout = computeResponsiveTwoPanels(safe, true, showRight, {
    pad: 14,
    gap: 10,
    leftFrac: 0.45,
    topFrac: 0.49,
    minSideBySideW: 520
  });
  return {
    left: layout.left,
    right: layout.right,
    stacked: layout.stacked
  };
}

function evalBuckling(params: LabParams) {
  const t = Number(params.thicknessMm ?? 1.5);
  const b = Number(params.widthMm ?? 60);
  const e0 = Number(params.imperfectionMm ?? 1.2);
  const loadFrac = Number(params.loadFrac ?? 0.6);

  const probe = computeShellBuckling({
    youngModulus: STEEL_E_MPA,
    nu: STEEL_NU,
    thicknessMm: t,
    widthMm: b,
    lengthMm: COLUMN_LENGTH_MM,
    imperfectionMm: e0,
    axialLoadKn: 0
  });

  return computeShellBuckling({
    youngModulus: STEEL_E_MPA,
    nu: STEEL_NU,
    thicknessMm: t,
    widthMm: b,
    lengthMm: COLUMN_LENGTH_MM,
    imperfectionMm: e0,
    axialLoadKn: loadFrac * probe.eulerPcrKn
  });
}

function evalCrush(params: LabParams) {
  const t = Number(params.thicknessMm ?? 1.5);
  const b = Number(params.widthMm ?? 60);
  const sigma0 = Number(params.sigmaYMpa ?? 300);
  const strokeFrac = Number(params.strokeFrac ?? 0.58);
  const maxStroke = TUBE_LENGTH_MM * 0.72;
  return computeWierzbickiCrush({
    widthMm: b,
    thicknessMm: t,
    flowStressMpa: sigma0,
    densityKgM3: STEEL_RHO,
    lengthMm: TUBE_LENGTH_MM,
    strokeMm: strokeFrac * maxStroke
  });
}

const Lab35Inspector: React.FC<LabInspectorProps<Lab35Sim>> = ({ params }) => {
  const mode = String(params.mode ?? "crush");
  const t = Number(params.thicknessMm ?? 1.5);
  const buck = evalBuckling(params);
  const crush = evalCrush(params);

  // Reference baseline at t = 2.0 mm to show linear t vs cubic t^3 scaling
  const refBuck = computeShellBuckling({
    youngModulus: STEEL_E_MPA,
    nu: STEEL_NU,
    thicknessMm: 2.0,
    widthMm: Number(params.widthMm ?? 60),
    lengthMm: COLUMN_LENGTH_MM,
    imperfectionMm: 1.0,
    axialLoadKn: 0
  });

  const cScale = buck.membraneRigidityC / refBuck.membraneRigidityC; // = t / 2
  const dScale = buck.bendingRigidityD / refBuck.bendingRigidityD; // = (t / 2)^3

  const W = 276;
  const H = 138;
  const barX = 14;
  const barMax = W - 28;

  return h(
    "div",
    { style: { display: "flex", flexDirection: "column", gap: 8 } },
    h(
      "svg",
      {
        viewBox: `0 0 ${W} ${H}`,
        style: { width: "100%", height: "auto", display: "block" }
      },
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
        `Shell Scaling vs t=2.0mm (curr t=${t.toFixed(1)}mm)`
      ),
      h(
        "text",
        { x: barX, y: 34, fontSize: 9.5, fontWeight: 600, fill: PALETTE.blue },
        `Membrane C ~ t : ${cScale.toFixed(2)}x (${(buck.membraneRigidityC / 1000).toFixed(0)} kN/mm)`
      ),
      h("rect", {
        x: barX,
        y: 39,
        width: barMax,
        height: 11,
        rx: 5.5,
        fill: PALETTE.soft,
        stroke: PALETTE.line
      }),
      h("rect", {
        x: barX,
        y: 39,
        width: clamp((cScale / 6.0) * barMax, 4, barMax),
        height: 11,
        rx: 5.5,
        fill: PALETTE.blue
      }),
      h(
        "text",
        { x: barX, y: 69, fontSize: 9.5, fontWeight: 600, fill: PALETTE.orange },
        `Bending D ~ t³ : ${dScale.toFixed(3)}x (${(buck.bendingRigidityD / 1000).toFixed(1)} N·m)`
      ),
      h("rect", {
        x: barX,
        y: 74,
        width: barMax,
        height: 11,
        rx: 5.5,
        fill: PALETTE.soft,
        stroke: PALETTE.line
      }),
      h("rect", {
        x: barX,
        y: 74,
        width: clamp((dScale / 6.0) * barMax, 3, barMax),
        height: 11,
        rx: 5.5,
        fill: PALETTE.orange
      }),
      h(
        "text",
        {
          x: barX,
          y: 106,
          fontSize: 9.2,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        mode === "crush"
          ? `M_p=${crush.plasticMomentMp.toFixed(1)} N·mm/mm · H=${crush.foldHalfWavelengthH.toFixed(1)} mm`
          : `P_cr=${buck.eulerPcrKn.toFixed(2)} kN · w=${buck.southwellDeflectionMm.toFixed(2)} mm`
      ),
      h(
        "text",
        {
          x: barX,
          y: 123,
          fontSize: 9.5,
          fontWeight: 700,
          fill: PALETTE.green,
          fontFamily: "ui-monospace, monospace"
        },
        mode === "crush"
          ? `P_m=${crush.meanCrushForceKn.toFixed(1)} kN · SEA=${crush.seaKjPerKg.toFixed(1)} kJ/kg`
          : `Total Eccentricity = ${buck.totalDeflectionMm.toFixed(2)} mm`
      )
    )
  );
};

export const lab35ShellBucklingHinges: LabDefinition<Lab35Sim> = {
  slug: "shell-buckling-plastic-hinges",
  code: "3.5",
  pillarId: "pillar3",
  title: "Shell Buckling & Plastic Hinge Super-Folding",
  shortTitle: "Buckling & Plastic Hinges",
  subtitle:
    "Membrane (t) vs bending (t³) shell scaling, Euler-Southwell imperfect bifurcation, and Wierzbicki-Abramowicz square crush-can hinges.",
  tags: ["Physics Theory", "Foundational", "2026 Frontier"],
  previewKind: "buckling",
  controlsSummary:
    "Drag the platen or stroke marker in Crush-Can mode; drag imperfection e₀ or axial load P/P_cr in Buckling mode.",
  landmarkPapers: ["wierzbicki1983", "hughes2000fem", "simo1998", "crashtral2026", "carcrashnet2026"],
  hasTransport: true,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Buckling & Plastic Hinges",
      body: "Press down on an empty aluminum soda can, and its walls do not squash uniformly like a solid rubber block. Instead, thin metal collapses in crisp repeating folds that soak up far more impact energy than a single sideways kink. In this lab, you will explore why thin walls prefer curling over squashing, why crooked slender struts snap early, and how hollow square crash rails turn collision energy into steady, survivable deceleration.",
      callout: "Membrane (t) vs bending (t³) shell scaling, Euler-Southwell imperfect bifurcation, and Wierzbicki-Abramowicz square crush-can hinges.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Structural Mechanics",
      title: "Why Thin Metal Folds Like an Accordion to Absorb Impact",
      body: "Automotive engineers harness this **progressive accordion folding** inside hollow square front crash rails. Look at the canvas right now: on the left, a hollow square steel tube collapses under a descending rigid steel plate.\n\nOn the right, the orange **force-stroke curve** plots crushing force in kilonewtons (`kN`) oscillating around the blue dashed mean force as each lobe forms. The green shaded area underneath equals the total **absorbed impact work** $\\int F(s)\\,ds$. Next, we uncover why thin sheets prefer curling into folds rather than compressing straight down.",
      callout: "Watch the hollow steel tube collapse into stacked plastic hinge lobes while the green shaded area accumulates absorbed crash work.",
      presetPatch: {
        mode: "crush",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.2
      },
      visibleLayers: ["crushTube", "forceCurve"],
      focusHandles: [],
      hudIndices: [0, 4],
      autoPlay: true,
      camera: { scale: 1.12, nx: 0.28, ny: 0.5 }
    },
    {
      id: "intro-2-scaling",
      kicker: "Thin-Shell Physics",
      title: "Why Membrane Stiffness Scales as t and Bending as t^3",
      body: "Slide 1 showed thin metal choosing to fold rather than compress uniformly. A sheet of printer paper gives the same clue: pull straight along the sheet and it feels remarkably strong, yet curl it between two fingers and it bends effortlessly. In thin-shell mechanics, pulling resistance is **membrane rigidity** $C$, and curling resistance is **bending rigidity** $D$.\n\nFor steel with stiffness $E = 210\\text{ GPa}$ and Poisson ratio $\\nu = 0.30$, pulling spreads evenly across wall thickness $t$, so $C = E t / (1 - \\nu^2)$ (in `kN/mm`). Bending integrates squared leverage $z^2$ across the wall ($\\int z^2\\,dz = t^3 / 12$), giving $D = E t^3 / (12(1 - \\nu^2))$ (in `N·m`).\n\nDo a quick gut check: halve wall thickness $t$, and stretching resistance $C$ drops `2x`, while bending resistance $D$ collapses `8x`! That shrinking $D / C = t^2 / 12$ ratio explains why thin walls always choose **inextensional folding** over squashing. Next, we see what that weak bending stiffness causes in a tall slender column.",
      callout: "Halving wall thickness $t$ cuts membrane stretching resistance `2x` yet collapses bending resistance `8x`, driving thin walls to fold.",
      presetPatch: {
        mode: "crush",
        thicknessMm: 1.0,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.55
      },
      visibleLayers: ["crushTube", "scalingCard"],
      focusHandles: [],
      hudIndices: [2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-buckling",
      kicker: "Column Stability",
      title: "Pinned Columns, Euler Buckling, and Initial Imperfection",
      body: "Slide 2 showed why thin walls resist bending far more weakly than compression. Now push straight down on a slender **pinned-pinned** column of length $L$ and cross-section inertia $I$ (the two slate pin circles let both ends swivel freely). A mathematically straight column stays upright until load $P$ hits **Euler's critical load** $P_{\\text{cr}} = \\pi^2 E I / L^2$, where it hits a sharp **bifurcation** (a sudden fork between snapping left or right).\n\nReal hardware is never mathematically straight. Manufacturing always leaves a tiny **initial imperfection** (crooked bow) $e_0$, drawn as the dashed gray curve on the left. Under compression, that slight crookedness gives vertical load $P$ an immediate lever arm, amplifying sideways deflection $w(P)$ along **Southwell's hyperbola**:\n\n$w(P) = \\frac{e_0}{P_{\\text{cr}}/P - 1}$\n\nGut-check $P = 0.5\\,P_{\\text{cr}}$: extra deflection equals $e_0$. Now check $P = 0.9\\,P_{\\text{cr}}$: the denominator shrinks to `0.11`, jumping deflection to `9` times $e_0$! That real physical amplification collapses slender struts well below $P_{\\text{cr}}$. Next, we see how box corners prevent sideways snapping and force progressive folding instead.",
      callout: "Pinned ends allow free rotation, and tiny initial bows $e_0$ round the sharp Euler fork into smooth early runaway deflection.",
      presetPatch: {
        mode: "buckling",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.6,
        loadFrac: 0.82,
        strokeFrac: 0.58
      },
      visibleLayers: ["bucklingCol", "southwellCurve"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-hinges",
      kicker: "Plastic Folding",
      title: "Plastic Hinge Moment and Toroidal Corner Stretching",
      body: "Slide 3 showed why global sideways buckling is dangerous in a crash: a strut kinks once at mid-span and loses almost all carrying capacity. A hollow square crush tube of width $b$ avoids that single-kink failure by forcing opposing walls to fold inward and outward in repeating accordion lobes, marked by orange **plastic hinge** dots yielding at average **flow stress** $\\sigma_0$.\n\nInside every crease of thickness $t$, the outer half pulls at $+\\sigma_0$ while the inner half pushes at $-\\sigma_0$. Multiplying force $\\sigma_0 (t/2)$ by lever arm $t/2$ gives the **plastic hinge moment** $M_p = \\frac{1}{4}\\sigma_0 t^2$ in `N·mm/mm` (bending torque per millimeter of crease width).\n\nWhy does every crushed tube pick one exact fold spacing? Very short folds pack in too many bending hinges, while very long folds stretch too much steel around the moving `90°` **toroidal corners**. Minimizing total plastic work uniquely locks the fold half-wavelength at $H = 0.99\\,b^{2/3} t^{1/3}$. Next, we turn that geometry into exact crushing force and energy efficiency.",
      callout: "Balancing plastic hinge bending $M_p = \\frac{1}{4}\\sigma_0 t^2$ against `90°` corner stretching uniquely fixes fold spacing $H$.",
      presetPatch: {
        mode: "crush",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.65
      },
      visibleLayers: ["crushTube"],
      focusHandles: [],
      hudIndices: [1, 2],
      autoPlay: false,
      camera: { scale: 1.05, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-pm-sea",
      kicker: "Crashworthiness",
      title: "Mean Crush Force and Specific Energy Absorption (SEA)",
      body: "Slide 4 derived the exact accordion fold spacing $H$ from the competition between crease bending and corner stretching. Each time a new lobe buckles and bottoms out, the orange force-stroke curve on the right traces one sawtooth peak and valley around the blue dashed **mean crush force**:\n\n$P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$\n\nThe green shaded area under that curve measures total absorbed impact energy $\\int F(s)\\,ds$. Dividing absorbed energy by the mass of the crushed steel walls ($4\\rho b t$ per unit length) gives **Specific Energy Absorption** ($\\text{SEA} = P_m / (4\\rho b t)$, in kilojoules per kilogram `kJ/kg`).\n\nHigh `SEA` means protecting passengers without weighing down a car or aircraft, and these analytical Wierzbicki formulas serve as an exact physics audit for nonlinear FEA and neural crash models alike. Next, you will test all four shell-stability laws live.",
      callout: "Stronger alloys and stockier $t/b$ proportions raise `SEA` (`kJ/kg`), providing an exact analytical benchmark for crash simulation.",
      presetPatch: {
        mode: "crush",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.72
      },
      visibleLayers: ["crushTube", "forceCurve"],
      focusHandles: [],
      hudIndices: [0, 3, 4],
      autoPlay: false,
      camera: { scale: 1.02, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    mode: "crush",
    thicknessMm: 1.5,
    widthMm: 60,
    sigmaYMpa: 300,
    imperfectionMm: 1.2,
    loadFrac: 0.6,
    strokeFrac: 0.58
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Stability / Collapse Mode",
      options: [
        { value: "crush", label: "Wierzbicki Crush-Can" },
        { value: "buckling", label: "Euler-Southwell Buckling" }
      ]
    },
    {
      kind: "slider",
      key: "thicknessMm",
      label: "Wall Thickness t",
      min: 0.6,
      max: 3.6,
      step: 0.1,
      unit: "mm",
      format: (v) => v.toFixed(1)
    },
    {
      kind: "slider",
      key: "widthMm",
      label: "Section Width b",
      min: 30,
      max: 100,
      step: 5,
      unit: "mm"
    },
    {
      kind: "slider",
      key: "sigmaYMpa",
      label: "Flow Stress σ₀",
      min: 150,
      max: 600,
      step: 10,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "crush") === "crush"
    },
    {
      kind: "slider",
      key: "imperfectionMm",
      label: "Initial Imperfection e₀",
      min: 0.2,
      max: 6.0,
      step: 0.2,
      unit: "mm",
      format: (v) => v.toFixed(1),
      visibleWhen: (p) => String(p.mode ?? "crush") === "buckling"
    },
    {
      kind: "slider",
      key: "loadFrac",
      label: "Axial Load P / P_cr",
      min: 0.05,
      max: 0.95,
      step: 0.02,
      format: (v) => `${(v * 100).toFixed(0)}%`,
      visibleWhen: (p) => String(p.mode ?? "crush") === "buckling"
    },
    {
      kind: "slider",
      key: "strokeFrac",
      label: "Crush Stroke Fraction",
      min: 0.05,
      max: 0.95,
      step: 0.02,
      format: (v) => `${(v * 100).toFixed(0)}%`,
      visibleWhen: (p) => String(p.mode ?? "crush") === "crush"
    }
  ],
  presets: [
    {
      id: "steel-rail",
      label: "Mild Steel Crush Rail (t=1.5)",
      description: "Progressive Wierzbicki accordion folding at P_m ≈ 30 kN and H ≈ 17.4 mm.",
      params: {
        mode: "crush",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.58
      }
    },
    {
      id: "thin-gauge",
      label: "Thin-Gauge High-Strength (t=0.8)",
      description: "D ~ t³ drops sharply when halving t, shortening fold wavelength H and raising SEA.",
      params: {
        mode: "crush",
        thicknessMm: 0.8,
        widthMm: 70,
        sigmaYMpa: 480,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.72
      }
    },
    {
      id: "euler-near-crit",
      label: "Near-Critical Euler (0.90 P_cr)",
      description: "Southwell curve w(P) = e₀/(P_cr/P - 1) blows up steeply near bifurcation.",
      params: {
        mode: "buckling",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.0,
        loadFrac: 0.9,
        strokeFrac: 0.58
      }
    },
    {
      id: "imperfect-column",
      label: "Large Imperfection (e₀=4.2mm)",
      description: "Initial geometric imperfection triggers premature lateral bending well below P_cr.",
      params: {
        mode: "buckling",
        thicknessMm: 1.2,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 4.2,
        loadFrac: 0.72,
        strokeFrac: 0.58
      }
    }
  ],
  initSim: () => ({ animPhase: 0, lastShowRight: true }),
  resetSim: (sim) => {
    sim.animPhase = 0;
  },
  stepSim: (sim, dt, params) => {
    if (dt <= 0) return;
    sim.animPhase += dt;
    const mode = String(params.mode ?? "crush");
    if (mode === "crush") {
      const cur = Number(params.strokeFrac ?? 0.58);
      let next = cur + dt * 0.22;
      if (next > 0.95) next = 0.08;
      params.strokeFrac = Number(next.toFixed(3));
    } else {
      const cur = Number(params.loadFrac ?? 0.6);
      let next = cur + dt * 0.16;
      if (next > 0.95) next = 0.08;
      params.loadFrac = Number(next.toFixed(3));
    }
  },
  getHud: (_sim, params) => {
    const mode = String(params.mode ?? "crush");
    const buck = evalBuckling(params);
    const crush = evalCrush(params);

    if (mode === "buckling") {
      return [
        { label: "Euler P_cr", value: buck.eulerPcrKn.toFixed(2), unit: "kN", tone: "blue" },
        {
          label: "Southwell w(P)",
          value: buck.southwellDeflectionMm.toFixed(2),
          unit: "mm",
          tone: buck.loadRatio > 0.85 ? "red" : "orange"
        },
        {
          label: "Membrane C",
          value: (buck.membraneRigidityC / 1000).toFixed(0),
          unit: "kN/mm",
          tone: "ink"
        },
        {
          label: "Bending D",
          value: (buck.bendingRigidityD / 1000).toFixed(1),
          unit: "N·m",
          tone: "purple"
        },
        {
          label: "Load P/P_cr",
          value: `${(buck.loadRatio * 100).toFixed(0)}%`,
          tone: buck.loadRatio > 0.85 ? "red" : "green"
        }
      ];
    }

    return [
      { label: "Mean Force P_m", value: crush.meanCrushForceKn.toFixed(2), unit: "kN", tone: "blue" },
      { label: "Hinge Moment M_p", value: crush.plasticMomentMp.toFixed(1), unit: "N·mm/mm", tone: "orange" },
      { label: "Half-Wave H", value: crush.foldHalfWavelengthH.toFixed(1), unit: "mm", tone: "purple" },
      { label: "SEA", value: crush.seaKjPerKg.toFixed(1), unit: "kJ/kg", tone: "green" },
      { label: "Absorbed Energy", value: crush.absorbedEnergyKj.toFixed(2), unit: "kJ", tone: "ink" }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "crush");

    if (mode === "buckling") {
      const showRight = hasLayer(state, "southwellCurve");
      state.sim.lastShowRight = showRight;
      const g = getLab35Geometry(safe, showRight);
      const buck = evalBuckling(state.params);
      const e0 = Number(state.params.imperfectionMm ?? 1.2);
      const loadFrac = Number(state.params.loadFrac ?? 0.6);

      const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
      const leftInner = {
        x: g.left.x + 12,
        y: g.left.y + lHeaderH,
        w: Math.max(40, g.left.w - 24),
        h: Math.max(40, g.left.h - lHeaderH - 12)
      };
      const colX = leftInner.x + leftInner.w * 0.44;
      const colBotY = leftInner.y + leftInner.h - 28;
      const colTopY = leftInner.y + 30;
      const midY = 0.5 * (colTopY + colBotY);
      const dispScale = clamp(leftInner.w * 0.02, 2.0, 5.0);
      const e0X = clamp(
        colX + e0 * dispScale * 2.5,
        colX + 10,
        leftInner.x + leftInner.w - 22
      );

      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12)
      };
      const px0 = rightInner.x + 42;
      const pw = Math.max(50, rightInner.w - 60);
      const py0 = rightInner.y + 18;
      const ph = Math.max(40, rightInner.h - 46);
      const maxW = 85;
      const pX = px0 + clamp(loadFrac, 0.05, 0.95) * pw;
      const pY = py0 + ph * (1 - clamp(buck.southwellDeflectionMm / maxW, 0, 1));

      const allHandles: DragHandle[] = [
        {
          id: "imperfection_e0",
          x: e0X,
          y: midY,
          radius: 8,
          label: `e₀ = ${e0.toFixed(1)} mm`
        }
      ];
      if (showRight) {
        allHandles.push({
          id: "load_p",
          x: pX,
          y: clamp(pY, py0 + 8, py0 + ph - 4),
          radius: 8.5,
          label: `P = ${(loadFrac * 100).toFixed(0)}% P_cr`
        });
      }
      return allHandles.filter((hd) => isHandleFocused(state, hd.id));
    }

    // Crush-can mode handles
    const showRight = hasLayer(state, "forceCurve");
    state.sim.lastShowRight = showRight;
    const g = getLab35Geometry(safe, showRight);
    const crush = evalCrush(state.params);
    const strokeFrac = Number(state.params.strokeFrac ?? 0.58);
    const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
    const leftInner = {
      x: g.left.x + 12,
      y: g.left.y + lHeaderH,
      w: Math.max(40, g.left.w - 24),
      h: Math.max(40, g.left.h - lHeaderH - 12)
    };
    const showCard = hasLayer(state, "scalingCard") || !showRight;
    const stackScalingCard = !showRight && showCard && leftInner.w <= 460;
    const baseY = stackScalingCard
      ? leftInner.y + leftInner.h - 134
      : leftInner.y + leftInner.h - 32;
    const tubePxH = stackScalingCard
      ? Math.max(58, baseY - leftInner.y - 32)
      : Math.max(70, leftInner.h - 72);
    const maxStrokePx = tubePxH * 0.72;
    const platenY = baseY - (tubePxH - strokeFrac * maxStrokePx);

    const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
    const rightInner = {
      x: g.right.x + 12,
      y: g.right.y + rHeaderH,
      w: Math.max(40, g.right.w - 24),
      h: Math.max(40, g.right.h - rHeaderH - 12)
    };
    const px0 = rightInner.x + 44;
    const pw = Math.max(50, rightInner.w - 60);
    const py0 = rightInner.y + 18;
    const ph = Math.max(40, rightInner.h - 46);
    const maxF = 55;

    const tubeCx =
      !showRight && leftInner.w > 460
        ? leftInner.x + leftInner.w * 0.34
        : leftInner.x + leftInner.w * 0.5;

    const allHandles: DragHandle[] = [
      {
        id: "crush_platen",
        x: tubeCx,
        y: platenY - 8,
        radius: 8.5,
        label: `Stroke ${(strokeFrac * 100).toFixed(0)}%`
      }
    ];
    if (showRight) {
      allHandles.push({
        id: "stroke_cursor",
        x: px0 + clamp(strokeFrac, 0.05, 0.95) * pw,
        y: py0 + ph * (1 - clamp(crush.instantForceKn / maxF, 0, 1)),
        radius: 8.5,
        label: `F = ${crush.instantForceKn.toFixed(1)} kN`
      });
    }
    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const g = getLab35Geometry(ctx.safe, sim.lastShowRight);

    if (handleId === "imperfection_e0") {
      const leftInnerX = g.left.x + 12;
      const leftInnerW = Math.max(40, g.left.w - 24);
      const colX = leftInnerX + leftInnerW * 0.44;
      const dispScale = clamp(leftInnerW * 0.02, 2.0, 5.0);
      const rawE0 = (ctx.x - colX) / (dispScale * 2.5);
      ctx.params.imperfectionMm = clamp(Math.round(rawE0 * 5) / 5, 0.2, 6.0);
    } else if (handleId === "load_p") {
      const rightInnerX = g.right.x + 12;
      const rightInnerW = Math.max(40, g.right.w - 24);
      const px0 = rightInnerX + 42;
      const pw = Math.max(50, rightInnerW - 60);
      const frac = clamp((ctx.x - px0) / pw, 0.05, 0.95);
      ctx.params.loadFrac = Math.round(frac * 50) / 50;
    } else if (handleId === "crush_platen") {
      const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
      const leftInnerY = g.left.y + lHeaderH;
      const leftInnerH = Math.max(40, g.left.h - lHeaderH - 12);
      const baseY = leftInnerY + leftInnerH - 32;
      const tubePxH = Math.max(70, leftInnerH - 72);
      const maxStrokePx = tubePxH * 0.72;
      const topUndefY = baseY - tubePxH;
      const frac = clamp((ctx.y + 8 - topUndefY) / maxStrokePx, 0.05, 0.95);
      ctx.params.strokeFrac = Math.round(frac * 50) / 50;
    } else if (handleId === "stroke_cursor") {
      const rightInnerX = g.right.x + 12;
      const rightInnerW = Math.max(40, g.right.w - 24);
      const px0 = rightInnerX + 44;
      const pw = Math.max(50, rightInnerW - 60);
      const frac = clamp((ctx.x - px0) / pw, 0.05, 0.95);
      ctx.params.strokeFrac = Math.round(frac * 50) / 50;
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "crush");

    if (mode === "buckling") {
      const showRight = hasLayer(state, "southwellCurve");
      state.sim.lastShowRight = showRight;
      const g = getLab35Geometry(safe, showRight);
      const buck = evalBuckling(state.params);
      const e0 = Number(state.params.imperfectionMm ?? 1.2);
      const loadFrac = Number(state.params.loadFrac ?? 0.6);

      const leftInner = drawPanelFrame(
        ctx,
        g.left.x,
        g.left.y,
        g.left.w,
        g.left.h,
        "Imperfect Euler Column (L = 320 mm)",
        `P_cr = ${buck.eulerPcrKn.toFixed(2)} kN`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const colX = leftInner.x + leftInner.w * 0.44;
      const colBotY = leftInner.y + leftInner.h - 28;
      const colTopY = leftInner.y + 30;
      const dispScale = clamp(leftInner.w * 0.02, 2.0, 5.0);

      // Center reference line
      ctx.save();
      ctx.strokeStyle = PALETTE.line;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(colX, colTopY);
      ctx.lineTo(colX, colBotY);
      ctx.stroke();
      ctx.restore();

      // Initial imperfection dashed curve e0 * sin(pi * s)
      ctx.save();
      ctx.strokeStyle = PALETTE.mute;
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i <= 32; i++) {
        const s = i / 32;
        const y = colBotY - s * (colBotY - colTopY);
        const x = colX + e0 * Math.sin(Math.PI * s) * dispScale * 2.5;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();

      // Loaded deflected column e0 + w(P)
      const totAmpPx = clamp(
        buck.totalDeflectionMm * dispScale * 2.5,
        2,
        leftInner.w * 0.45
      );
      ctx.strokeStyle = loadFrac > 0.85 ? PALETTE.red : PALETTE.orange;
      ctx.lineWidth = clamp(Number(state.params.thicknessMm ?? 1.5) * 2.6, 3, 9);
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i <= 36; i++) {
        const s = i / 36;
        const y = colBotY - s * (colBotY - colTopY);
        const x = colX + totAmpPx * Math.sin(Math.PI * s);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // Pinned end triangles
      ctx.fillStyle = PALETTE.slate;
      ctx.beginPath();
      ctx.arc(colX, colBotY, 4.5, 0, Math.PI * 2);
      ctx.arc(colX, colTopY, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Axial load arrow P
      drawArrow(ctx, colX, colTopY - 24, colX, colTopY - 5, {
        color: PALETTE.red,
        lineWidth: 2.2
      });

      drawPillRow(
        ctx,
        [
          { text: "Dash: Bow e₀", color: PALETTE.sub, border: PALETTE.line },
          {
            text: `Solid: e₀+w(P) (${buck.southwellDeflectionMm.toFixed(1)} mm)`,
            color: loadFrac > 0.85 ? PALETTE.red : PALETTE.orange,
            border: loadFrac > 0.85 ? PALETTE.red : PALETTE.orange
          }
        ],
        leftInner.x + 6,
        leftInner.y + leftInner.h - 19,
        leftInner.w - 12,
        { align: "center", rowH: 18 }
      );
      ctx.restore();

      // Right Panel: Euler-Southwell Bifurcation Curve
      const rightInner = drawPanelFrame(
        ctx,
        g.right.x,
        g.right.y,
        g.right.w,
        g.right.h,
        "Euler-Southwell Curve: w(P) = e₀ / (P_cr/P - 1)",
        `P/P_cr = ${(loadFrac * 100).toFixed(0)}%`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
      ctx.clip();

      const px0 = rightInner.x + 42;
      const pw = Math.max(50, rightInner.w - 60);
      const py0 = rightInner.y + 18;
      const ph = Math.max(40, rightInner.h - 46);
      const maxW = 85;

      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(px0, py0);
      ctx.lineTo(px0, py0 + ph);
      ctx.lineTo(px0 + pw, py0 + ph);
      ctx.stroke();

      // Asymptote at P = P_cr
      ctx.save();
      ctx.strokeStyle = PALETTE.red;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px0 + pw, py0);
      ctx.lineTo(px0 + pw, py0 + ph);
      ctx.stroke();
      ctx.restore();

      // Curve
      ctx.beginPath();
      buck.curve.forEach((pt, idx) => {
        const x = px0 + (pt.pKn / buck.eulerPcrKn) * pw;
        const y = py0 + ph * (1 - clamp(pt.wMm / maxW, 0, 1));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.4;
      ctx.stroke();

      ctx.font = '600 9px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText("w(P) mm", px0 + 4, py0 + 8);
      ctx.font = '500 8px ui-monospace, monospace';
      ctx.textAlign = "right";
      ctx.fillText(maxW.toFixed(0), px0 - 5, py0 + 8);
      if (ph >= 44) {
        ctx.fillText((maxW * 0.5).toFixed(0), px0 - 5, py0 + ph * 0.5 + 3);
      }
      ctx.fillText("0", px0 - 5, py0 + ph + 3);
      ctx.textAlign = "center";
      ctx.fillText("0", px0 + 6, py0 + ph + 13);
      if (rightInner.w >= 300) {
        ctx.fillText("0.5 P_cr", px0 + pw * 0.5, py0 + ph + 13);
      }
      ctx.fillStyle = PALETTE.red;
      ctx.textAlign = "right";
      ctx.fillText("P_cr", px0 + pw, py0 + ph + 13);

      drawBadge(
        ctx,
        `D/C = t²/12 = ${buck.rigidityRatioDoverC.toFixed(3)} mm²`,
        px0 + pw * 0.48,
        py0 + 18,
        PALETTE.purple,
        { bounds: rightInner }
      );
      ctx.restore();

      const handles = lab35ShellBucklingHinges.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: hd.id === "load_p" ? PALETTE.red : PALETTE.orange,
          bounds: hd.id === "load_p" ? rightInner : leftInner
        });
      }
      return;
    }

    // CRUSH-CAN MODE
    const showForceCurve = hasLayer(state, "forceCurve");
    const showScalingCard = hasLayer(state, "scalingCard") || !showForceCurve;
    state.sim.lastShowRight = showForceCurve;
    const g = getLab35Geometry(safe, showForceCurve);
    const crush = evalCrush(state.params);
    const buck = evalBuckling(state.params);
    const strokeFrac = Number(state.params.strokeFrac ?? 0.58);
    const t = Number(state.params.thicknessMm ?? 1.5);
    const b = Number(state.params.widthMm ?? 60);

    const leftInner = drawPanelFrame(
      ctx,
      g.left.x,
      g.left.y,
      g.left.w,
      g.left.h,
      showForceCurve ? "Wierzbicki Square Crush-Can Folding" : "Thin-Shell Rigidity Scaling (t vs t³) & Folding",
      `t = ${t.toFixed(1)} mm · H = ${crush.foldHalfWavelengthH.toFixed(1)} mm`,
      PALETTE.orange
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
    ctx.clip();

    const stackScalingCard = !showForceCurve && showScalingCard && leftInner.w <= 460;
    const baseY = stackScalingCard
      ? leftInner.y + leftInner.h - 134
      : leftInner.y + leftInner.h - 32;
    const tubePxH = stackScalingCard
      ? Math.max(58, baseY - leftInner.y - 32)
      : Math.max(70, leftInner.h - 72);
    const maxStrokePx = tubePxH * 0.72;
    const curStrokePx = strokeFrac * maxStrokePx;
    const platenY = baseY - (tubePxH - curStrokePx);
    const tubeW = clamp(b * 1.45, 56, leftInner.w * 0.42);
    const cx =
      !showForceCurve && leftInner.w > 460
        ? leftInner.x + leftInner.w * 0.34
        : leftInner.x + leftInner.w * 0.5;
    const wallPx = clamp(t * 1.6, 2, 5.5);

    // Rigid base floor
    ctx.fillStyle = PALETTE.soft;
    ctx.fillRect(cx - tubeW * 0.85, baseY, tubeW * 1.7, 10);
    ctx.strokeStyle = PALETTE.slate;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - tubeW * 0.85, baseY);
    ctx.lineTo(cx + tubeW * 0.85, baseY);
    ctx.stroke();

    // Ghost undeformed tube height
    ctx.save();
    ctx.strokeStyle = PALETTE.mute;
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.1;
    ctx.strokeRect(cx - tubeW * 0.5, baseY - tubePxH, tubeW, tubePxH);
    ctx.restore();

    // Accordion super-folding profile:
    // Top region near platen develops active folds of half-wavelength H; lower region stays straight
    const totalFolds = Math.max(2, Math.round(TUBE_LENGTH_MM / (2 * crush.foldHalfWavelengthH)));
    const foldsFormed = clamp(crush.numFoldsFormed, 0, totalFolds);
    const foldedZoneH = Math.min(tubePxH - curStrokePx, (foldsFormed / totalFolds) * (tubePxH - curStrokePx) + 18);
    const foldAmp = clamp(crush.foldHalfWavelengthH * 0.75, 8, 20) * clamp(strokeFrac * 1.5, 0.2, 1);

    const nSegs = Math.max(12, Math.round(foldsFormed * 6) + 4);
    const leftPts: [number, number][] = [];
    const rightPts: [number, number][] = [];
    const hingePts: [number, number][] = [];

    for (let i = 0; i <= nSegs; i++) {
      const frac = i / nSegs; // 0 = base, 1 = platen
      const y = baseY - frac * (tubePxH - curStrokePx);
      const distFromPlaten = (baseY - y);
      let wave = 0;
      const topDist = y - platenY;
      if (topDist <= foldedZoneH + 8) {
        const localPhase = (topDist / Math.max(12, foldedZoneH)) * Math.max(1, foldsFormed) * Math.PI * 2;
        const env = clamp(1 - topDist / Math.max(24, foldedZoneH + 12), 0, 1);
        // Triangle/accordion hinge wave
        wave = Math.sin(localPhase) * foldAmp * env;
      }
      leftPts.push([cx - tubeW * 0.5 - wave, y]);
      rightPts.push([cx + tubeW * 0.5 + wave, y]);
      if (i > 0 && i < nSegs && Math.abs(wave) > foldAmp * 0.65 && i % 2 === 0) {
        hingePts.push([cx - tubeW * 0.5 - wave, y]);
        hingePts.push([cx + tubeW * 0.5 + wave, y]);
      }
    }

    // Fill tube interior
    ctx.beginPath();
    leftPts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    for (let i = rightPts.length - 1; i >= 0; i--) {
      ctx.lineTo(rightPts[i][0], rightPts[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(42, 120, 214, 0.1)";
    ctx.fill();

    // Draw folded side walls
    ctx.strokeStyle = PALETTE.blue;
    ctx.lineWidth = wallPx;
    ctx.lineJoin = "round";
    for (const pts of [leftPts, rightPts]) {
      ctx.beginPath();
      pts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.stroke();
    }

    // Plastic hinge crease markers (M_p)
    ctx.fillStyle = PALETTE.orange;
    for (const [hx, hy] of hingePts) {
      ctx.beginPath();
      ctx.arc(hx, hy, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // Moving top rigid impactor platen
    drawRoundedBox(ctx, cx - tubeW * 0.72, platenY - 14, tubeW * 1.44, 14, 3, {
      fill: PALETTE.slate,
      stroke: PALETTE.ink
    });

    // Inline Membrane C ~ t vs Bending D ~ t^3 scaling card when single-panel focus is active
    if (!showForceCurve && showScalingCard) {
      const refBuck = computeShellBuckling({
        youngModulus: STEEL_E_MPA,
        nu: STEEL_NU,
        thicknessMm: 2.0,
        widthMm: b,
        lengthMm: COLUMN_LENGTH_MM,
        imperfectionMm: 1.0,
        axialLoadKn: 0
      });
      const cScale = buck.membraneRigidityC / refBuck.membraneRigidityC;
      const dScale = buck.bendingRigidityD / refBuck.bendingRigidityD;
      const cardW = stackScalingCard ? Math.max(180, leftInner.w - 16) : clamp(leftInner.w * 0.42, 200, 300);
      const cardX = stackScalingCard ? leftInner.x + 8 : leftInner.x + leftInner.w - cardW - 12;
      const cardH = stackScalingCard ? 124 : 152;
      const cardY = stackScalingCard ? leftInner.y + leftInner.h - cardH - 6 : leftInner.y + 18;
      drawRoundedBox(ctx, cardX, cardY, cardW, cardH, 10, {
        fill: "rgba(248, 250, 252, 0.96)",
        stroke: PALETTE.line
      });
      const mw = Math.max(80, cardW - 24);
      ctx.font = '700 11px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.ink;
      ctx.textAlign = "left";
      ctx.fillText(`Rigidity vs t = 2.0 mm`, cardX + 12, cardY + (stackScalingCard ? 17 : 22), mw);

      const barW = cardW - 24;
      ctx.font = '600 10px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.blue;
      ctx.fillText(`Membrane C ~ t : ${cScale.toFixed(2)}x`, cardX + 12, cardY + (stackScalingCard ? 36 : 48), mw);
      drawRoundedBox(ctx, cardX + 12, cardY + (stackScalingCard ? 42 : 56), barW, stackScalingCard ? 10 : 12, 5, { fill: PALETTE.soft, stroke: PALETTE.line });
      drawRoundedBox(ctx, cardX + 12, cardY + (stackScalingCard ? 42 : 56), clamp((cScale / 6.0) * barW, 4, barW), stackScalingCard ? 10 : 12, 5, {
        fill: PALETTE.blue
      });

      ctx.fillStyle = PALETTE.orange;
      ctx.fillText(`Bending D ~ t³ : ${dScale.toFixed(3)}x`, cardX + 12, cardY + (stackScalingCard ? 66 : 90), mw);
      drawRoundedBox(ctx, cardX + 12, cardY + (stackScalingCard ? 72 : 98), barW, stackScalingCard ? 10 : 12, 5, { fill: PALETTE.soft, stroke: PALETTE.line });
      drawRoundedBox(ctx, cardX + 12, cardY + (stackScalingCard ? 72 : 98), clamp((dScale / 6.0) * barW, 4, barW), stackScalingCard ? 10 : 12, 5, {
        fill: PALETTE.orange
      });

      drawPillLabel(
        ctx,
        `D/C = t²/12 = ${(t * t / 12).toFixed(3)} mm²`,
        cardX + cardW * 0.5,
        cardY + (stackScalingCard ? 104 : 132),
        { color: PALETTE.purple, border: PALETTE.purple, bounds: { x: cardX + 4, w: cardW - 8 } }
      );
    }

    if (!stackScalingCard) {
      drawPillRow(
        ctx,
        [
          { text: "Orange Dot: Hinge M_p", color: PALETTE.orange, border: PALETTE.orange },
          { text: "Dash: Undeformed", color: PALETTE.sub, border: PALETTE.line }
        ],
        leftInner.x + 6,
        leftInner.y + leftInner.h - 19,
        leftInner.w - 12,
        { align: "center", rowH: 18 }
      );
    }

    ctx.restore();

    // Right Panel: Force-Displacement Sawtooth & P_m
    if (showForceCurve) {
      const rightInner = drawPanelFrame(
        ctx,
        g.right.x,
        g.right.y,
        g.right.w,
        g.right.h,
        "Crush Force-Stroke & Mean P_m",
        `P_m = ${crush.meanCrushForceKn.toFixed(1)} kN · SEA = ${crush.seaKjPerKg.toFixed(1)} kJ/kg`,
        PALETTE.green
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
      ctx.clip();

      const px0 = rightInner.x + 44;
      const pw = Math.max(50, rightInner.w - 60);
      const py0 = rightInner.y + 18;
      const ph = Math.max(40, rightInner.h - 46);
      const maxS = TUBE_LENGTH_MM * 0.72;
      const maxF = 55;

      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(px0, py0);
      ctx.lineTo(px0, py0 + ph);
      ctx.lineTo(px0 + pw, py0 + ph);
      ctx.stroke();

      // Shaded absorbed energy area up to current stroke (with interpolated cutoff at curS)
      const curS = strokeFrac * maxS;
      ctx.beginPath();
      ctx.moveTo(px0, py0 + ph);
      let prevPt = crush.forceCurve[0];
      let cutForce = prevPt ? prevPt.forceKn : 0;
      for (let i = 0; i < crush.forceCurve.length; i++) {
        const pt = crush.forceCurve[i];
        if (pt.strokeMm > curS) {
          const span = Math.max(1e-6, pt.strokeMm - prevPt.strokeMm);
          const alpha = clamp((curS - prevPt.strokeMm) / span, 0, 1);
          cutForce = prevPt.forceKn + alpha * (pt.forceKn - prevPt.forceKn);
          break;
        }
        const x = px0 + (pt.strokeMm / maxS) * pw;
        const y = py0 + ph * (1 - clamp(pt.forceKn / maxF, 0, 1));
        ctx.lineTo(x, y);
        prevPt = pt;
        cutForce = pt.forceKn;
      }
      const curSX = px0 + (curS / maxS) * pw;
      const curSY = py0 + ph * (1 - clamp(cutForce / maxF, 0, 1));
      ctx.lineTo(curSX, curSY);
      ctx.lineTo(curSX, py0 + ph);
      ctx.closePath();
      ctx.fillStyle = "rgba(27, 175, 122, 0.16)";
      ctx.fill();

      // Mean crushing force P_m dashed line
      const yPm = py0 + ph * (1 - clamp(crush.meanCrushForceKn / maxF, 0, 1));
      ctx.save();
      ctx.strokeStyle = PALETTE.blue;
      ctx.setLineDash([5, 3]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(px0, yPm);
      ctx.lineTo(px0 + pw, yPm);
      ctx.stroke();
      ctx.restore();

      // Full sawtooth force curve
      ctx.beginPath();
      crush.forceCurve.forEach((pt, idx) => {
        const x = px0 + (pt.strokeMm / maxS) * pw;
        const y = py0 + ph * (1 - clamp(pt.forceKn / maxF, 0, 1));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = PALETTE.orange;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.font = '600 9px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "left";
      ctx.fillText("F (kN)", px0 + 4, py0 + 8);
      ctx.font = '500 8px ui-monospace, monospace';
      ctx.textAlign = "right";
      ctx.fillText(maxF.toFixed(0), px0 - 5, py0 + 6);
      if (ph >= 44) {
        ctx.fillText((maxF * 0.5).toFixed(0), px0 - 5, py0 + ph * 0.5 + 3);
      }
      ctx.fillText("0", px0 - 5, py0 + ph + 3);
      ctx.textAlign = "center";
      ctx.fillText("0 mm", px0 + 12, py0 + ph + 13);
      if (rightInner.w >= 300) {
        ctx.fillText(`${(maxS * 0.5).toFixed(0)}`, px0 + pw * 0.5, py0 + ph + 13);
      }
      ctx.textAlign = "right";
      ctx.fillText(`${maxS.toFixed(0)} mm`, px0 + pw, py0 + ph + 13);

      drawPillRow(
        ctx,
        [
          { text: `P_m = ${crush.meanCrushForceKn.toFixed(1)} kN`, color: PALETTE.blue, border: PALETTE.blue },
          { text: "Green Area: Work", color: PALETTE.green, border: PALETTE.green }
        ],
        px0,
        py0 + 10,
        pw,
        { align: "right", rowH: 18 }
      );

      ctx.restore();
    }

    const handles = lab35ShellBucklingHinges.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent: PALETTE.orange,
        bounds: hd.id === "crush_platen" ? leftInner : g.right
      });
    }
  },
  Inspector: Lab35Inspector,
  steps: [
    {
      id: "membrane-vs-bending",
      title: "Thin-Shell Membrane (t) vs Bending (t^3)",
      body: "On screen right now, the hollow steel crash tube starts at baseline wall thickness $t = 2.0\\text{ mm}$. Both in-plane **membrane rigidity** $C$ and out-of-plane **bending rigidity** $D$ sit at `1.00x` on the scaling card beside the tube.\n\nA lightweighting engineer proposes cutting wall thickness $t$ in half to save `50%` of the rail's mass, assuming both stretching resistance $C$ and curling resistance $D$ will drop proportionally by `2x`.\n\nPut that linear-scaling assumption to the test at half the starting thickness or thinner ($t \\le 1.0\\text{ mm}$) and compare how the blue $C$ and orange $D$ readouts diverge.",
      tryPrompt:
        "Falsify the linear-scaling assumption by testing a shell wall at half the starting gauge or thinner ($t \\le 1.0\\text{ mm}$) and comparing $C$ against $D$.",
      presetPatch: {
        mode: "crush",
        thicknessMm: 2.0,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.45
      },
      visibleControls: ["thicknessMm", "widthMm"],
      visibleLayers: ["crushTube", "scalingCard"],
      focusHandles: ["crush_platen"],
      hudIndices: [0, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reach a thin-wall regime ($t \\le 1.0\\text{ mm}$) to expose the divergence between membrane rigidity $C$ and bending rigidity $D$.",
        hint: "Why does integrating bending leverage $z^2$ across $[-t/2, +t/2]$ produce a different thickness exponent in $D = E t^3 / (12(1 - \\nu^2))$ than integrating $1$ in $C = E t / (1 - \\nu^2)$?",
        check: (_sim, params) => Number(params.thicknessMm ?? 2.0) <= 1.0,
        progressText: (_sim, params) => {
          const tNow = Number(params.thicknessMm ?? 2.0);
          const dRatio = Math.pow(tNow / 2.0, 3);
          return `t = ${tNow.toFixed(1)} mm · C = ${(tNow / 2.0).toFixed(2)}x · D = ${dRatio.toFixed(3)}x`;
        },
        insight:
          "Because $D/C = t^2/12$ shrinks quadratically, thin panels buckle and fold instead of carrying uniform compressive membrane strain."
      },
      takeaway:
        "Shell bending stiffness scales as $t^3$ while membrane stiffness scales as $t$, driving thin rails toward local inextensional folding.",
      whyExplanation:
        "You just refuted linear shell scaling directly on the Kirchhoff-Love rigidities. Halving wall thickness cuts in-plane membrane resistance $C \\propto t$ by `2x`, yet collapses bending resistance $D \\propto t^3$ by `8x` because outer skins sit half as far from the neutral axis, shrinking $D/C = t^2/12$ fourfold. That cubic drop explains why thin panels prefer inextensional creasing over uniform compression; the engineering tradeoff is that ultra-thin gauges save weight yet buckle earlier and demand finer crash meshes. Next, we see how weak bending causes slender struts to snap sideways.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Kirchhoff-Love Shell Rigidities",
        formula:
          "C = \\frac{E\\,t}{1 - \\nu^2}, \\qquad D = \\frac{E\\,t^3}{12(1 - \\nu^2)}, \\qquad \\frac{D}{C} = \\frac{t^2}{12}",
        note: "Halving thickness $t$ cuts axial membrane rigidity $C$ by $2\\times$ yet collapses bending rigidity $D$ by $8\\times$.",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "euler-southwell",
      title: "Euler-Southwell Imperfect Column Bifurcation",
      bridgePages: [
        {
          id: "bridge-scaling-to-buckling",
          kicker: "Concept Bridge",
          title: "How Weak Bending Turns Compression Into Sideways Snap",
          body: "Step 1 showed why thin walls resist bending far more weakly than axial squashing ($D \\sim t^3$ versus $C \\sim t$). Now push downward on a slender **pinned-pinned** column whose ends swivel freely on the two slate pins. An idealized perfectly straight strut stands upright until compressive force $P$ reaches Euler's critical load $P_{\\text{cr}} = \\pi^2 E I / L^2$.\n\nReal columns always start with a slight manufacturing crookedness $e_0$ (the dashed gray outline). That tiny bow gives the vertical load a lever arm right away, bending Euler's sharp vertical fork into **Southwell's smooth hyperbola** $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$ for total sideways bow $e_0 + w(P)$ (solid orange curve). Next, test how fast that real deflection grows below $P_{\\text{cr}}$.",
          callout: "Tiny initial manufacturing bows $e_0$ erase the sharp Euler fork and trigger steep sideways deflection well below $P_{\\text{cr}}$.",
          presetPatch: { mode: "buckling", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.65, strokeFrac: 0.58 },
          visibleLayers: ["bucklingCol", "southwellCurve"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the pinned column carries `45%` of Euler's critical load ($P = 0.45\\,P_{\\text{cr}}$) with a subtle $e_0 = 1.0\\text{ mm}$ manufacturing bow, so extra sideways deflection $w(P)$ sits gently below `1 mm`.\n\nA structural intern inspects this calm baseline and extrapolates linearly: doubling axial load from `45%` to `85%` or `90%` of $P_{\\text{cr}}$ should merely double sideways bending to under `2 mm`, keeping the column safe right up to $P = P_{\\text{cr}}$.\n\nFalsify that linear-extrapolation claim on the imperfect column by exploring the high-load or large-bow regime ($P / P_{\\text{cr}} \\ge 85\\%$ or $w(P) \\ge 5.5\\text{ mm}$).",
      tryPrompt:
        "Falsify the linear-extrapolation claim by testing the imperfect column in the steep Southwell runaway regime ($P / P_{\\text{cr}} \\ge 85\\%$ or $w(P) \\ge 5.5\\text{ mm}$).",
      presetPatch: {
        mode: "buckling",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.0,
        loadFrac: 0.45,
        strokeFrac: 0.58
      },
      visibleControls: ["loadFrac", "imperfectionMm"],
      visibleLayers: ["bucklingCol", "southwellCurve"],
      focusHandles: ["load_p", "imperfection_e0"],
      hudIndices: [0, 1, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Drive the imperfect column into nonlinear Southwell runaway ($P \\ge 0.85\\,P_{\\text{cr}}$ or $w(P) \\ge 5.5\\text{ mm}$) before ideal Euler buckling.",
        hint: "In Southwell's hyperbola $w(P) = e_0 / (P_{\\text{cr}} / P - 1)$, what happens to the denominator $(P_{\\text{cr}}/P - 1)$ as $P / P_{\\text{cr}}$ approaches $1$?",
        check: (_sim, params) =>
          Number(params.loadFrac ?? 0.45) >= 0.85 || evalBuckling(params).southwellDeflectionMm >= 5.5,
        progressText: (_sim, params) => {
          const b = evalBuckling(params);
          return `P / P_cr = ${(b.loadRatio * 100).toFixed(0)}% · w(P) = ${b.southwellDeflectionMm.toFixed(2)} mm`;
        },
        insight:
          "Geometric imperfection removes sharp bifurcation and triggers rapid lateral runaway well before $P$ ever reaches $P_{\\text{cr}}$."
      },
      takeaway:
        "Initial imperfections amplify along Southwell's hyperbola $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$, collapsing slender columns before ideal Euler buckling.",
      whyExplanation:
        "You just refuted linear load extrapolation on a real imperfect strut. Because bending moment $P(e_0 + w)$ feeds back on its own sideways deflection, $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$ climbs hyperbolically (reaching $9\\,e_0$ at `90%` of $P_{\\text{cr}}$). In real hardware, combined axial and bending stress on the concave side hits plastic yield well before elastic $P_{\\text{cr}}$, forcing designers to apply strict Koiter imperfection knockdown factors. Next, we turn single-kink collapse into controlled accordion folding.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Euler-Southwell Amplification",
        formula:
          "P_{\\text{cr}} = \\frac{\\pi^2 E I}{L^2}, \\qquad w(P) = \\frac{e_0}{P_{\\text{cr}} / P - 1}",
        note: "As $P \\to P_{\\text{cr}}$, any nonzero crookedness $e_0$ drives lateral deflection toward divergence.",
        citations: ["simo1998"]
      }
    },
    {
      id: "wierzbicki-folding",
      title: "Wierzbicki-Abramowicz Plastic Hinge Folding",
      bridgePages: [
        {
          id: "bridge-buckling-to-folding",
          kicker: "Concept Bridge",
          title: "Turning Elastic Buckling Into Controlled Accordion Collapse",
          body: "Step 2 showed why global sideways buckling is a poor shock absorber: the entire strut kinks once and gives up. In a hollow square crash can, however, the four right-angle corners stiffen the edges and force the flat side walls to fold inward and outward in repeating accordion lobes.\n\nEach fold consumes plastic work in two places: bending along horizontal hinge lines (capacity $M_p = \\frac{1}{4}\\sigma_0 t^2$ in `N·mm/mm`) and stretching steel around the `90°` traveling **toroidal corners**. Minimizing total work per fold cycle uniquely locks the fold half-wavelength at $H = 0.99\\,b^{2/3} t^{1/3}$. Next, test how crushing force behaves across deep progressive collapse.",
          callout: "Controlled progressive folding forces steel to yield repeatedly over the full crush stroke instead of snapping once sideways.",
          presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.4 },
          visibleLayers: ["crushTube", "forceCurve"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now at `15%` crush stroke, the hollow square steel rail has barely initiated its first buckle lobe, and the green absorbed-work area under the orange force-stroke curve on the right is still small.\n\nRemembering how a buckled strut loses load capacity once bent in Step 2, a student predicts that compressing this square crash rail deeply (`>= 65%` stroke) will cause its resisting force to collapse permanently toward zero after the very first peak.\n\nTest that prediction through deep progressive collapse (`>= 65%` stroke) and inspect the sawtooth force response.",
      tryPrompt:
        "Test whether crushing force collapses to zero after the first buckle by exploring deep progressive collapse (at least `65%` stroke).",
      presetPatch: {
        mode: "crush",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.15
      },
      visibleControls: ["strokeFrac", "widthMm"],
      visibleLayers: ["crushTube", "forceCurve"],
      focusHandles: ["crush_platen", "stroke_cursor"],
      hudIndices: [0, 1, 2, 4],
      usesClock: true,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Compress the square rail to at least `65%` stroke to test whether force collapses or sustains a periodic folding plateau.",
        hint: "Once a single accordion lobe of height $2H$ folds flat and locks against itself, why does crushing load transfer into forming a brand-new lobe rather than dropping to zero?",
        check: (_sim, params) => Number(params.strokeFrac ?? 0.15) >= 0.65,
        progressText: (_sim, params) => {
          const c = evalCrush(params);
          return `Stroke ${(Number(params.strokeFrac ?? 0.15) * 100).toFixed(0)}% · Folds = ${c.numFoldsFormed.toFixed(1)} · H = ${c.foldHalfWavelengthH.toFixed(1)} mm`;
        },
        insight:
          "Balancing plastic hinge bending work $M_p$ against extensional corner stretching locks in the fold half-wavelength $H$."
      },
      takeaway:
        "Progressive super-folding balances plastic hinge bending with corner stretching to fix fold wavelength $H$ and mean plateau force $P_m$.",
      whyExplanation:
        "You just refuted the single-kink collapse prediction by generating Wierzbicki's repeating super-folding cycle. Each completed lobe locks solidly and passes axial load into the next intact $2H$ segment, keeping crushing force oscillating steadily around the blue dashed mean plateau $P_m$ so the green work area $\\int F(s)\\,ds$ grows steadily up to densification near `73%` stroke. Next, we test how to maximize energy absorbed per kilogram of rail mass.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Wierzbicki Super-Folding Wavelength",
        formula:
          "M_p = \\tfrac{1}{4}\\sigma_0\\,t^2, \\qquad H = 0.99\\,b^{2/3}\\,t^{1/3}",
        note: "Minimizing dissipated plastic energy per fold cycle $2H$ sets the sawtooth lobe period in square automotive crash cans.",
        citations: ["wierzbicki1983"]
      }
    },
    {
      id: "crush-force-sea",
      title: "Mean Crush Force P_m & Specific Energy Absorption",
      body: "Step 3 showed the orange force curve oscillating steadily around the blue dashed **mean crush force** $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$. At the current mild-steel baseline ($\\sigma_0 = 300\\text{ MPa}$, $t = 1.5\\text{ mm}$, $b = 60\\text{ mm}$), **Specific Energy Absorption** ($\\text{SEA} = P_m / (4\\rho b t)$, energy absorbed per kilogram of rail mass) sits near `10.6 kJ/kg`.\n\nA chassis engineer argues that changing wall dimensions cannot meaningfully improve `SEA` because thickening or reshaping the tube changes both force $P_m$ and wall mass $4\\rho b t$ together.\n\nFalsify that fixed-efficiency claim by redesigning the rail's material and cross-section to achieve $\\text{SEA} \\ge 18.0\\text{ kJ/kg}$, then answer the Concept Check.",
      tryPrompt:
        "Falsify the fixed-efficiency claim by finding an alloy and cross-section design that reaches $\\text{SEA} \\ge 18.0\\text{ kJ/kg}$, then answer the Concept Check.",
      presetPatch: {
        mode: "crush",
        thicknessMm: 1.5,
        widthMm: 60,
        sigmaYMpa: 300,
        imperfectionMm: 1.2,
        loadFrac: 0.6,
        strokeFrac: 0.65
      },
      visibleControls: ["sigmaYMpa", "thicknessMm", "widthMm"],
      visibleLayers: ["crushTube", "forceCurve"],
      focusHandles: ["crush_platen", "stroke_cursor"],
      hudIndices: [3, 0, 2, 4],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Redesign the crash rail to achieve high-efficiency Specific Energy Absorption ($\\text{SEA} \\ge 18.0\\text{ kJ/kg}$).",
        hint: "When you divide $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$ by wall mass per unit length $4\\rho b t$, which exponents remain on $\\sigma_0$, thickness $t$, and width $b$?",
        check: (_sim, params) => evalCrush(params).seaKjPerKg >= 18.0,
        progressText: (_sim, params) => {
          const c = evalCrush(params);
          return `SEA = ${c.seaKjPerKg.toFixed(1)} kJ/kg · P_m = ${c.meanCrushForceKn.toFixed(1)} kN`;
        },
        insight:
          "Higher alloy flow stress $\\sigma_0$ and stockier $t/b$ wall ratios boost mean crushing force faster than added tube mass, lifting `SEA`."
      },
      microCheck: {
        question:
          "According to Wierzbicki-Abramowicz super-folding theory, if an engineer doubles a square crash rail's wall thickness $t$ while keeping section width $b$ and flow stress $\\sigma_0$ unchanged, by what factor does mean crushing force $P_m$ increase?",
        options: [
          "$2^1 = 2.00\\times$, scaling linearly with cross-sectional wall area.",
          "$2^{5/3} \\approx 3.17\\times$, because hinge moment scales as $t^2$ while fold wavelength scales as $t^{1/3}$.",
          "$2^2 = 4.00\\times$, scaling identically with plastic hinge moment $M_p$.",
          "$2^3 = 8.00\\times$, scaling identically with elastic bending rigidity $D$."
        ],
        correctIndex: 1,
        hint: "Inside $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$, how does replacing $t$ with $2t$ combine the hinge-moment factor $t^2$ with the fold-length denominator $t^{1/3}$?",
        explanation:
          "Because mean crush force scales as $t^{5/3} b^{1/3}$ (combining $t^2$ hinge work divided by $t^{1/3}$ fold length), doubling $t$ multiplies $P_m$ by $2^{5/3} \\approx 3.17\\times$. That super-linear exponent is why stockier walls raise `SEA` even after dividing by added mass."
      },
      takeaway:
        "Mean crush force scales as $t^{5/3} b^{1/3}$, providing an exact analytical energy-absorption benchmark for structural and neural crash models.",
      whyExplanation:
        "You just refuted the fixed-efficiency claim using Wierzbicki's exact scaling algebra. Dividing $P_m \\propto \\sigma_0 t^{5/3} b^{1/3}$ by wall mass $4\\rho b t$ leaves $\\text{SEA} \\propto (\\sigma_0 / \\rho)(t/b)^{2/3}$, showing that stronger alloys, thicker gauges, and narrower cross-sections raise energy absorption per kilogram. The real engineering tradeoff is capping peak deceleration force $F_{\\text{peak}}$ below occupant injury limits while keeping $L/b$ short enough to prevent Euler snapping. Next, Lab 3.6 brings Pillar 3 together across time integrators, linkages, and five contact solvers.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Mean Crush Force P_m & SEA",
        formula:
          "P_m = 13.06\\,\\sigma_0\\,t^{5/3}\\,b^{1/3}, \\qquad \\text{SEA} \\approx \\frac{P_m}{4\\,\\rho\\,b\\,t}",
        note: "Full-car crash surrogates must resolve millimeter hinge creases accurately so predicted energy absorption matches analytical `SEA` bounds.",
        citations: ["wierzbicki1983", "carcrashnet2026", "crashtral2026"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab35-q1",
      kicker: "Concept Check",
      title: "Bending-to-Membrane Ratio Under Wall Thinning",
      question:
        "An engineer trims a sheet-metal panel's thickness $t$ from `2.0 mm` to `1.0 mm` (`2x` thinner). A colleague claims the bending-to-membrane stiffness ratio $D / C = t^2 / 12$ also drops by `2x`. What is the flaw in their estimate?",
      options: [
        "Both $C$ and $D$ drop by `2x`, so the ratio $D / C$ stays strictly constant.",
        "Membrane rigidity $C \\propto t$ drops by `2x` while bending rigidity $D \\propto t^3$ drops by `8x`, so $D / C$ drops by `4x` (quadratically with $t$).",
        "Membrane rigidity $C$ stays constant while bending rigidity $D$ drops by `4x`, giving a `4x` ratio drop.",
        "Bending rigidity $D$ drops by `2x` while membrane rigidity $C$ drops by `8x`, making thin sheets resist bending better than stretching."
      ],
      correctIndex: 1,
      hint: "Compute how $(t/2)^3 / (t/2)$ compares to $t^3 / t$: by what factor does $D / C = t^2 / 12$ change when $t$ is halved?",
      explanation:
        "Halving $t$ multiplies $C$ by $1/2$ and $D$ by $(1/2)^3 = 1/8$, reducing their ratio $D / C = t^2 / 12$ by $(1/8)/(1/2) = 1/4$ (`4x`). That quadratic drop in relative bending stiffness forces thin panels into inextensional folding.",
      presetPatch: { mode: "crush", thicknessMm: 1.0, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.45 },
      visibleLayers: ["crushTube", "scalingCard"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q2",
      kicker: "Concept Check",
      title: "Hyperbolic Amplification in Southwell Buckling",
      question:
        "A slender pinned column starts with a small initial crooked bow $e_0$. According to Southwell's hyperbola $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$, how does its extra sideways deflection $w(P)$ change when axial load rises from $0.5\\,P_{\\text{cr}}$ to $0.9\\,P_{\\text{cr}}$?",
      options: [
        "It stays strictly zero until $P$ exceeds $1.0\\,P_{\\text{cr}}$, where bifurcation begins.",
        "It scales linearly with load ratio, rising by `1.8x` from $0.5\\,e_0$ to $0.9\\,e_0$.",
        "It multiplies ninefold, jumping from $1.0\\,e_0$ at $0.5\\,P_{\\text{cr}}$ to $9.0\\,e_0$ at $0.9\\,P_{\\text{cr}}$ due to hyperbolic amplification.",
        "It doubles from $1.0\\,e_0$ to $2.0\\,e_0$ because $P_{\\text{cr}}/P$ drops roughly in half."
      ],
      correctIndex: 2,
      hint: "Evaluate $1 / (P_{\\text{cr}}/P - 1)$ at $P_{\\text{cr}}/P = 2$ and again at $P_{\\text{cr}}/P = 10/9$: what is their ratio?",
      explanation:
        "At $P = 0.5\\,P_{\\text{cr}}$, $w = e_0 / (2 - 1) = 1.0\\,e_0$. At $P = 0.9\\,P_{\\text{cr}}$, $w = e_0 / (10/9 - 1) = 9.0\\,e_0$. This steep `9x` jump from less than doubling the load explains why real imperfect columns fail well below $P_{\\text{cr}}$.",
      presetPatch: { mode: "buckling", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.88, strokeFrac: 0.58 },
      visibleLayers: ["bucklingCol", "southwellCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q3",
      kicker: "Concept Check",
      title: "Fold Wavelength Scaling With Section Width",
      question:
        "Suppose a designer doubles a square crash can's section width $b$ while holding wall thickness $t$ fixed. According to $H = 0.99\\,b^{2/3} t^{1/3}$, how does the fold half-wavelength $H$ change, and what physical energy competition drives that shift?",
      options: [
        "$H$ stays unchanged because fold spacing depends only on wall thickness $t$ and yield stress $\\sigma_0$.",
        "$H$ shrinks by `2x` because wider walls are easier to buckle into tighter creases.",
        "$H$ doubles (`2x`) because fold geometry always remains an exact `1:1` square aspect ratio with $b$.",
        "$H$ grows by $2^{2/3} \\approx 1.59\\times$: wider walls lengthen each horizontal plastic hinge line, shifting the minimum-work balance between hinge bending and toroidal corner stretching toward longer folds."
      ],
      correctIndex: 3,
      hint: "Substitute $2b$ into $H = 0.99\\,b^{2/3} t^{1/3}$ and ask whether wider panels raise horizontal hinge-bending cost relative to corner stretching?",
      explanation:
        "Doubling $b$ scales $H$ by $2^{2/3} \\approx 1.59\\times$. Longer horizontal crease lines make frequent folds more expensive in bending work $M_p$, so minimizing total work per cycle shifts the tube toward fewer, taller accordion lobes.",
      presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.65 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q4",
      kicker: "Concept Check",
      title: "When Lengthening a Crash Rail Triggers Global Buckling",
      question:
        "To absorb `3x` more crash energy, an engineer triples the length $L$ of a square steel crash rail while keeping cross-section width $b$ and thickness $t$ unchanged. Why can that redesign fail catastrophically instead of tripling absorbed energy?",
      options: [
        "Euler's global buckling load $P_{\\text{cr}} = \\pi^2 E I / L^2$ drops by `9x`, falling below the progressive folding plateau $P_m$ so the rail kinks sideways once instead of accordion folding.",
        "Tripling length $L$ triples the fold half-wavelength $H$, cutting mean crushing force $P_m$ by `3x`.",
        "Longer rails violate plastic volume conservation $\\det F_p = 1$, doubling wall density $\\rho$.",
        "Tripling $L$ drives bending rigidity $D$ down by `27x` along the side walls."
      ],
      correctIndex: 0,
      hint: "Compare how global Euler buckling load $P_{\\text{cr}} = \\pi^2 E I / L^2$ scales with length $L$ versus how local folding force $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$ depends on $L$?",
      explanation:
        "Local accordion crushing force $P_m$ is independent of rail length $L$, whereas Euler's global buckling load drops quadratically as $1/L^2$ (`9x` lower for `3x` length). Once $P_{\\text{Euler}} < P_m$, the rail collapses in a low-energy global sideways kink.",
      presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.68 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q5",
      kicker: "Concept Check",
      title: "Constant-Mass Geometry Swap and Specific Energy Absorption",
      question:
        "On a fixed-mass budget (keeping cross-section area $4 b t$ constant), an intern doubles section width $b \\to 2b$ while halving wall thickness $t \\to t/2$ at the same flow stress $\\sigma_0$. Using $\\text{SEA} \\propto (\\sigma_0 / \\rho)(t/b)^{2/3}$, what actually happens to Specific Energy Absorption (`SEA`)?",
      options: [
        "`SEA` stays completely unchanged because rail mass per unit length $4\\rho b t$ is unchanged.",
        "`SEA` drops by $4^{2/3} \\approx 2.52\\times$, because $t/b$ shrinks fourfold and mean crush force $P_m \\propto t^{5/3} b^{1/3}$ falls sharply on thinner walls.",
        "`SEA` rises by $2^{2/3} \\approx 1.59\\times$ because the wider tube increases section inertia $I$.",
        "`SEA` drops by `8x` matching the cubic elastic bending rigidity drop."
      ],
      correctIndex: 1,
      hint: "Substitute $t' = t/2$ and $b' = 2b$ into $(t'/b')^{2/3}$: by what factor does $t/b$ change, and what is that factor raised to the $2/3$ power?",
      explanation:
        "Keeping $bt$ constant while setting $t' = t/2$ and $b' = 2b$ divides the wall-proportion ratio $t/b$ by four. Since $\\text{SEA} \\propto (t/b)^{2/3}$, energy absorbed per kilogram falls by $4^{2/3} \\approx 2.52\\times$, showing why stockier $t/b$ proportions outperform ultra-wide thin foils.",
      presetPatch: { mode: "crush", thicknessMm: 2.2, widthMm: 50, sigmaYMpa: 420, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.65 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "Progressive Axial Crushing, CFE, and Crush Initiators",
      category: "theory",
      markdown:
        "A crash energy absorber must dissipate kinetic energy $E_0 = \\int_0^{\\delta_{\\max}} F(s)\\,ds$ while capping peak initial buckling load $F_{\\text{peak}}$ below occupant injury thresholds [@wierzbicki1983]. Engineers quantify pulse uniformity via **crush force efficiency** $\\text{CFE} = P_m / F_{\\text{peak}}$ and stamp small corner beads (**crush initiators**) near the front end to lower the initial elastic spike and guarantee progressive folding rather than Euler snapping.",
      formula: "E_{\\text{abs}} = \\int_0^{\\delta_{\\max}} F(s)\\,ds \\approx P_m\\,\\delta_{\\max}, \\qquad \\text{CFE} = \\frac{P_m}{F_{\\text{peak}}}",
      citations: ["wierzbicki1983"]
    },
    {
      id: "dd-intro-2-scaling",
      slideId: "intro-2-scaling",
      title: "Kirchhoff-Love Thin-Shell Constitutive Integration",
      category: "theory",
      markdown:
        "Integrating plane-stress elasticity across shell thickness $z \\in [-t/2, +t/2]$ yields in-plane membrane resultants $\\mathbf{N} = C\\,\\boldsymbol{\\varepsilon}$ from $\\int_{-t/2}^{t/2} dz = t$ and bending moments $\\mathbf{M} = D\\,\\boldsymbol{\\kappa}$ from $\\int_{-t/2}^{t/2} z^2\\,dz = t^3 / 12$ [@hughes2000fem]. Because stretching costs $(b/t)^2$ more energy than bending, thin sheets deform nearly isometrically (zero Gaussian curvature change) except along narrow creases and corners.",
      formula: "C = \\frac{E t}{1 - \\nu^2}, \\qquad D = \\frac{E t^3}{12(1 - \\nu^2)}, \\qquad \\frac{D}{C} = \\frac{t^2}{12}",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-3-buckling",
      slideId: "intro-3-buckling",
      title: "Euler Bifurcation ODE and Southwell Plot Identification",
      category: "theory",
      markdown:
        "For a pinned column with initial bow $w_0(x) = e_0\\sin(\\pi x / L)$, equilibrium $E I\\,w'' + P(w + w_0) = 0$ solves exactly to $w(x) = \\frac{e_0}{P_{\\text{cr}}/P - 1}\\sin(\\pi x / L)$ [@simo1998]. Rearranging to $w/P = (w + e_0)/P_{\\text{cr}}$ produces **Southwell's plot**: plotting $w/P$ versus $w$ from non-destructive lab tests yields a straight line whose inverse slope reveals the exact buckling load $P_{\\text{cr}}$ before the column breaks.",
      formula: "E I\\,\\frac{d^2 w}{dx^2} + P\\big(w + w_0\\big) = 0 \\implies \\frac{w}{P} = \\frac{1}{P_{\\text{cr}}}w + \\frac{e_0}{P_{\\text{cr}}}",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-4-hinges",
      slideId: "intro-4-hinges",
      title: "Fully Plastic Hinge Moment and Traveling Toroidal Corners",
      category: "theory",
      markdown:
        "When a cross-section of thickness $t$ yields completely at flow stress $\\sigma_0$ (approximated by the average of yield and ultimate strength), the tensile and compressive stress blocks generate ultimate plastic moment $M_p = \\int_{-t/2}^{t/2} \\sigma_0 |z|\\,dz = \\frac{1}{4}\\sigma_0 t^2$ per unit crease length [@wierzbicki1983]. Wierzbicki's basic folding element splits internal dissipation into three mechanisms: horizontal hinge lines, inclined traveling hinges, and continuous toroidal stretching around the corner radius $r$.",
      formula: "M_p = \\int_{-t/2}^{t/2} \\sigma_0 |z|\\,dz = \\frac{1}{4}\\sigma_0 t^2",
      citations: ["wierzbicki1983"]
    },
    {
      id: "dd-intro-5-pm-sea",
      slideId: "intro-5-pm-sea",
      title: "Minimizing Dissipated Work Per Fold Cycle and Dynamic Effects",
      category: "theory",
      markdown:
        "Minimizing total internal energy $E_{\\text{fold}}(H, r)$ divided by effective crush distance $2H$ with respect to fold half-wavelength $H$ and corner rolling radius $r$ gives $H = 0.99\\,b^{2/3} t^{1/3}$ and $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$ for symmetric square tubes [@wierzbicki1983]. In real high-speed crashes, strain-rate hardening (Cowper-Symonds law) raises dynamic flow stress $\\sigma_0$ by `15%` to `30%` above quasi-static values [@carcrashnet2026].",
      formula: "\\frac{\\partial}{\\partial H}\\left(\\frac{E_{\\text{bend}} + E_{\\text{toroid}}}{2H}\\right) = 0 \\implies H = 0.99\\,b^{2/3} t^{1/3}",
      citations: ["wierzbicki1983", "carcrashnet2026"]
    },
    {
      id: "dd-step-1-scaling",
      slideId: "membrane-vs-bending",
      title: "Effective Buckling Length and Shell Mesh Resolution",
      category: "systems",
      markdown:
        "In finite-element crash modeling, accurately resolving local shell folds requires at least `4` to `6` shell elements per fold half-wavelength $H$ [@hughes2000fem]. Because $H \\propto t^{1/3}$ shrinks on thin automotive gauges (`0.8` to `1.5 mm`), coarse meshes artificially stiffen creases and overestimate $P_m$, which is why industrial crash meshes use `3` to `5 mm` Belytschko-Tsay shell elements.",
      formula: "\\Delta x_{\\text{mesh}} \\le \\frac{H}{5} \\approx 0.20\\,b^{2/3} t^{1/3}",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-bridge-1-buckling",
      slideId: "bridge-scaling-to-buckling",
      title: "Koiter Imperfection Sensitivity in Thin Cylinders vs Columns",
      category: "theory",
      markdown:
        "A pinned Euler column has a **stable symmetric** post-buckling branch, so small imperfections round the peak gently without drastic load drop. By contrast, thin-walled cylindrical shells (like rocket boosters or beverage cans) have **unstable asymmetric** post-buckling paths where a thickness-scale dimple can knock actual buckling strength down to `20%` to `40%` of the classical analytical threshold [@simo1998].",
      formula: "P_{\\text{actual}} = \\gamma_{\\text{knockdown}}(e_0 / t)\\,P_{\\text{cr}}, \\qquad \\gamma_{\\text{knockdown}} \\ll 1 \\text{ for cylinders}",
      citations: ["simo1998"]
    },
    {
      id: "dd-step-2-buckling",
      slideId: "euler-southwell",
      title: "Transition From Elastic Euler Buckling to Inelastic Yielding",
      category: "theory",
      markdown:
        "Even before $P$ reaches $P_{\\text{cr}}$, the extreme fiber stress on the concave side of a bowed column combines axial compression and bending: $\\sigma_{\\max} = P/A + P(e_0 + w(P)) c / I$ [@simo1998]. Once $\\sigma_{\\max}$ hits yield $\\sigma_y$, local plasticity collapses the tangent modulus $E_t \\ll E$, snapping the column permanently at a load significantly lower than elastic $P_{\\text{cr}}$.",
      formula: "\\sigma_{\\max} = \\frac{P}{A} + \\frac{P\\,c}{I}\\left(\\frac{e_0}{1 - P / P_{\\text{cr}}}\\right) \\le \\sigma_y",
      citations: ["simo1998"]
    },
    {
      id: "dd-bridge-2-folding",
      slideId: "bridge-buckling-to-folding",
      title: "Critical Aspect Ratio Separating Global Buckling From Folding",
      category: "theory",
      markdown:
        "Whether a square rail crushes progressively or kinks globally hinges on comparing local folding load $P_m$ against global Euler load $P_{\\text{Euler}} \\propto E b^3 t / L^2$ [@wierzbicki1983]. Because $P_{\\text{Euler}}$ drops as $1/L^2$ while $P_m$ is length-independent, exceeding a critical slenderness $(L/b)_{\\text{crit}}$ switches failure to low-energy global kinking unless trigger beads or internal baffles intervene.",
      formula: "P_{\\text{fold}} < P_{\\text{Euler}}(L, b, t) \\implies \\text{progressive accordion collapse}",
      citations: ["wierzbicki1983"]
    },
    {
      id: "dd-step-3-folding",
      slideId: "wierzbicki-folding",
      title: "Effective Crushing Distance and Bottoming-Out Densification",
      category: "theory",
      markdown:
        "A real folded metal lobe cannot flatten to zero thickness because the stacked steel walls hit each other after roughly `72%` to `77%` of the original fold height $2H$ [@wierzbicki1983]. Beyond that effective crushing distance $\\delta_{\\text{eff}} \\approx 0.73 L$, the tube **densifies** (bottoms out solidly) and force spikes steeply, so crash engineers size rail length to absorb the entire impact before densification.",
      formula: "\\delta_{\\text{eff}} \\approx 0.73\\,L, \\qquad N_{\\text{folds}} \\approx \\frac{\\delta}{2H}",
      citations: ["wierzbicki1983"]
    },
    {
      id: "dd-step-4-sea",
      slideId: "crush-force-sea",
      title: "Auditing Neural Crash Surrogates Against Wierzbicki SEA Bounds",
      category: "systems",
      markdown:
        "Modern neural crash benchmarks such as `CarCrashNet` [@carcrashnet2026] and foundation models like `Crashtral` [@crashtral2026] must preserve millimeter-scale hinge folds over hundreds of milliseconds. Comparing learned crush force plateaus and integrated absorbed energy against Wierzbicki's closed-form $P_m$ and `SEA` provides an immediate physics-based sanity check against over-smoothed crease predictions.",
      formula: "\\text{SEA} = \\frac{\\int_0^{\\delta_{\\max}} F(s)\\,ds}{\\rho\\,A_{\\text{wall}}\\,L} \\approx 3.265\\,\\frac{\\sigma_0}{\\rho}\\left(\\frac{t}{b}\\right)^{2/3}",
      citations: ["wierzbicki1983", "carcrashnet2026", "crashtral2026"]
    }
  ]
};
