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
      id: "intro-1-hook",
      kicker: "Structural Mechanics",
      title: "Why Thin Metal Folds Like an Accordion to Absorb Impact",
      body: "Press down on an empty aluminum soda can and its walls do not squash uniformly like a solid rubber block. Instead, thin metal collapses in crisp repeating folds that soak up far more energy than a single sideways kink. Automotive engineers build hollow square front crash rails to harness this exact **progressive accordion folding**, turning sudden collision energy into steady, survivable deceleration.\n\nOn screen, the left panel shows a hollow square steel crash tube collapsing under a descending rigid steel plate. The right panel plots the orange **force-stroke curve**, showing how crushing force in kilonewtons (`kN`) oscillates around the blue dashed mean force as each fold forms. The green shaded area underneath equals the total **absorbed impact work** $\\int F(s)\\,ds$. Next, we uncover why thin sheets prefer curling into folds rather than compressing straight down.",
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
      body: "Slide 1 showed thin metal choosing to fold rather than compress uniformly. A sheet of printer paper gives the exact same clue: try tearing it by pulling straight along the sheet and it feels remarkably strong, yet curl it between two fingers and it bends effortlessly. In thin-shell mechanics, pulling resistance is called **membrane rigidity** $C$, and curling resistance is called **bending rigidity** $D$.\n\nFor steel with stiffness $E = 210\\text{ GPa}$ and Poisson bulge ratio $\\nu = 0.30$, membrane rigidity scales linearly with wall thickness $t$ as $C = E t / (1 - \\nu^2)$ (measured in `kN/mm`). Bending rigidity integrates squared distance $z^2$ from the centerline across the wall ($\\int z^2\\,dz = t^3 / 12$), giving $D = E t^3 / (12(1 - \\nu^2))$ (measured in `N·m`). Because outer skins sit farther from the neutral axis, halving $t$ cuts stretching resistance by `2x` yet collapses bending resistance by `8x`! That growing $D / C = t^2 / 12$ gap explains why thin walls always prefer **inextensional folding** over compression. Next, we see what that weak bending stiffness causes in a tall slender column.",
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
      body: "Slide 2 showed why thin walls resist bending far more weakly than compression. Now push straight down on a slender **pinned-pinned** column of length $L$ and cross-section inertia $I$ (the two slate pin circles let the ends swivel freely). An ideally straight mathematical column stays perfectly vertical until axial load $P$ hits **Euler's critical load** $P_{\\text{cr}} = \\pi^2 E I / L^2$, where it hits a sharp **bifurcation** (a sudden fork between snapping left or right).\n\nReal hardware is never mathematically straight: manufacturing always leaves a tiny **initial imperfection** (crooked bow) $e_0$, drawn as the dashed gray curve on the left. Under compression, that slight crookedness gives the vertical load a lever arm, amplifying total sideways deflection $e_0 + w(P)$ (solid orange curve) along **Southwell's hyperbola** $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$. That real physical amplification collapses slender struts well below $P_{\\text{cr}}$. Next, we see how box corners prevent sideways snapping and force progressive folding instead.",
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
      body: "Slide 3 showed why global sideways buckling is dangerous in a crash: a strut bends once at mid-span and loses almost all carrying capacity. A hollow square crush tube of width $b$ avoids that single-kink failure by forcing opposing walls to fold inward and outward in repeating accordion lobes, marked by the orange **plastic hinge** dots where steel bends permanently at its average **flow stress** $\\sigma_0$.\n\nInside every crease of thickness $t$, the outer half pulls at $+\\sigma_0$ while the inner half pushes at $-\\sigma_0$. Multiplying force $\\sigma_0 (t/2)$ by lever arm $t/2$ gives the **plastic hinge moment** $M_p = \\frac{1}{4}\\sigma_0 t^2$ in `N·mm/mm` (bending torque per millimeter of crease width). Why does every crushed tube pick one exact fold spacing? Very short folds pack in too many bending hinges, while very long folds stretch too much metal around the moving `90°` **toroidal corners**. Minimizing total plastic work uniquely locks the fold half-wavelength at $H = 0.99\\,b^{2/3} t^{1/3}$. Next, we turn that geometry into exact crushing force and energy efficiency.",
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
      body: "Slide 4 derived the exact accordion fold spacing $H$ from the competition between crease bending and corner stretching. Each time a new lobe buckles and bottoms out, the orange force-stroke curve on the right traces one sawtooth peak and valley around the blue dashed **mean crush force** $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$.\n\nNotice how cleanly this connects material physics to lightweight vehicle design. The green shaded area under the curve measures total absorbed impact energy $\\int F(s)\\,ds$, and dividing that absorbed energy by the mass of the crushed tube walls gives **Specific Energy Absorption** ($\\text{SEA} = P_m / (4\\rho b t)$, in kilojoules per kilogram `kJ/kg`). High `SEA` means protecting passengers without weighing down a car or aircraft, and these analytical Wierzbicki formulas serve as an exact physics audit for nonlinear FEA and neural crash models alike. Next, you will test all four shell-stability laws live.",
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
      body: "We open our live thin-shell experiments by testing the huge stiffness gap between stretching a metal sheet and curving it. In-plane **membrane rigidity** $C = E t / (1 - \\nu^2)$ grows linearly with thickness $t$, whereas **bending rigidity** $D = E t^3 / (12(1 - \\nu^2))$ grows as the cube of thickness because outer fibers carry far more leverage than the centerline.\n\nWatch the scaling card beside the crush tube as you adjust wall thickness. Thin out the steel gauge dramatically relative to the starting wall and compare how rapidly the orange bending bar collapses compared to the blue membrane bar.",
      tryPrompt:
        "Thin out the steel wall gauge and compare how quickly orange bending rigidity $D \\sim t^3$ collapses compared to blue membrane rigidity $C \\sim t$.",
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
        prompt: "Thin the shell wall by at least half so cubic bending rigidity collapses roughly eightfold relative to the starting gauge.",
        hint: "Move the Wall Thickness slider down to half of its starting value or thinner and watch the orange bending bar drop toward one-eighth.",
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
        "You just verified the cubic thickness scaling of Kirchhoff-Love shell theory. Cutting wall gauge in half dropped membrane resistance by a factor of two while collapsing bending resistance by a factor of eight, explaining why sheet metal always yields by curving into creases rather than thickening uniformly. Next, we see how weak bending stiffness causes slender struts to snap sideways.",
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
          body: "Step 1 showed why thin walls resist bending far more weakly than axial squashing ($D \\sim t^3$ versus $C \\sim t$). Now push downward on a slender **pinned-pinned** column whose ends swivel freely on the two slate pins. An idealized perfectly straight strut stands upright until compressive force $P$ reaches Euler's critical load $P_{\\text{cr}} = \\pi^2 E I / L^2$.\n\nReal columns always start with a slight manufacturing crookedness $e_0$ (the dashed gray outline). That tiny bow gives the vertical load a lever arm right away, bending Euler's sharp vertical fork into **Southwell's smooth hyperbola** $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$ for total sideways bow $e_0 + w(P)$ (solid orange curve). Next, load the imperfect strut into runaway lateral bending.",
          callout: "Tiny initial manufacturing bows $e_0$ erase the sharp Euler fork and trigger steep sideways deflection well below $P_{\\text{cr}}$.",
          presetPatch: { mode: "buckling", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.65, strokeFrac: 0.58 },
          visibleLayers: ["bucklingCol", "southwellCurve"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Because thin sections bend far more easily than they compress, slender struts risk sudden sideways buckling under axial load. On the left, the dashed gray line shows the unloaded crookedness $e_0$, while the solid orange strut shows the loaded total bow $e_0 + w(P)$.\n\nOn the right, the Southwell curve climbs steeply toward the vertical asymptote at $P = P_{\\text{cr}}$. Increase the axial load toward the critical threshold (or increase initial imperfection $e_0$) and watch how quickly sideways deflection runs away even before $P$ reaches $P_{\\text{cr}}$.",
      tryPrompt:
        "Load the imperfect column close to Euler's critical threshold (or amplify its initial crookedness) to trigger steep hyperbolic Southwell bending.",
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
        prompt: "Drive the imperfect column into steep Southwell runaway bending before reaching ideal Euler buckling.",
        hint: "Drag the load handle rightward toward the critical asymptote on the right plot, or pull the initial imperfection handle outward until lateral deflection climbs rapidly.",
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
        "You just saw why real trusses, rocket shells, and thin frames fail below idealized Euler predictions. Any nonzero geometric bow $e_0$ creates an immediate bending moment $P(e_0 + w)$ that amplifies hyperbolically as $P$ approaches $P_{\\text{cr}}$, forcing structural codes to apply strict imperfection knockdown factors. Next, we turn collapse from a single sideways snap into energy-absorbing accordion folding.",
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
          body: "Step 2 showed why global sideways buckling is a poor shock absorber: the entire strut kinks once and gives up. In a hollow square crash can, however, the four right-angle corners stiffen the edges and force the flat side walls to fold inward and outward in repeating accordion lobes.\n\nEach fold consumes plastic work in two places: bending along horizontal hinge lines (capacity $M_p = \\frac{1}{4}\\sigma_0 t^2$ in `N·mm/mm`) and stretching steel around the `90°` traveling **toroidal corners**. Minimizing total work per fold cycle uniquely locks the fold half-wavelength at $H = 0.99\\,b^{2/3} t^{1/3}$. Next, compress the tube deeply to watch multiple lobes stack up.",
          callout: "Controlled progressive folding forces steel to yield repeatedly over the full crush stroke instead of snapping once sideways.",
          presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.4 },
          visibleLayers: ["crushTube", "forceCurve"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Instead of letting a front crash rail fold sideways like an unstable column, safety engineers trigger controlled **progressive super-folding**. Each orange dot marks a plastic hinge line ($M_p = \\frac{1}{4}\\sigma_0 t^2$) where steel bends permanently while the four `90°` corners stretch toroidally, locking the periodic half-wavelength $H$.\n\nDrive the rigid platen deeply down the tube (or press **Play**) to stack multiple accordion hinge lobes on the left while tracing out the sawtooth force plateau and green absorbed-work area on the right.",
      tryPrompt:
        "Compress the top crush platen deep down the tube (or press **Play**) to stack multiple periodic plastic hinge lobes and trace the green absorbed-work area.",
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
        prompt: "Compress the square tube deeply enough to stack multiple periodic plastic hinge lobes and build a clear sawtooth force plateau.",
        hint: "Drag the orange crush platen far downward (or move the Crush Stroke slider into the upper third of its range) until at least four lobes form.",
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
        "You just generated Wierzbicki's progressive super-folding cycle across the crash tube. Because each new lobe repeats the exact energy minimum between hinge bending and toroidal corner stretching, the crushing force oscillates steadily around a predictable plateau instead of collapsing to zero after the first kink. Next, we optimize the rail's energy absorbed per kilogram.",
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
      body: "Step 3 showed the orange force curve oscillating steadily around the blue dashed **mean crush force** $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$, with the green area underneath recording absorbed work. In real vehicle design, adding thick heavy steel easily raises total force, yet extra mass hurts efficiency and stopping distance.\n\nEngineers therefore optimize **Specific Energy Absorption** ($\\text{SEA} = P_m / (4\\rho b t)$, in `kJ/kg`), which measures crash energy absorbed per kilogram of rail mass. Notice how mass cancels down to $\\text{SEA} \\propto (\\sigma_0 / \\rho)(t/b)^{2/3}$. Upgrade the alloy flow stress and wall proportions until you push `SEA` into the high-efficiency regime, then answer the Concept Check.",
      tryPrompt:
        "Redesign the crash rail's alloy flow stress and wall proportions to push Specific Energy Absorption into the high-efficiency regime, then answer the Concept Check.",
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
        prompt: "Upgrade the crush-can geometry and alloy flow stress to push Specific Energy Absorption into the high-efficiency regime.",
        hint: "Because SEA scales with alloy flow stress and the ratio of thickness to width, try increasing Flow Stress and Wall Thickness (or narrowing Section Width) until SEA climbs strongly.",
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
        hint: "Combine plastic hinge moment $M_p \\propto t^2$ with fold wavelength $H \\propto t^{1/3}$ inside $P_m = 13.06\\,\\sigma_0 t^{5/3} b^{1/3}$.",
        explanation:
          "Because mean crush force scales as $t^{5/3} b^{1/3}$ (combining $t^2$ hinge work divided by $t^{1/3}$ fold length), doubling $t$ multiplies $P_m$ by $2^{5/3} \\approx 3.17\\times$. That super-linear exponent is why thicker walls raise `SEA` even after dividing by added mass."
      },
      takeaway:
        "Mean crush force scales as $t^{5/3} b^{1/3}$, providing an exact analytical energy-absorption benchmark for structural and neural crash models.",
      whyExplanation:
        "You just optimized a structural crush-can using Wierzbicki's exact scaling laws. Because $P_m \\propto \\sigma_0 t^{5/3} b^{1/3}$ rises faster with wall thickness than tube mass ($\\propto b t$), stronger alloys and stockier $t/b$ ratios deliver higher `SEA` per kilogram. Next, Lab 3.6 brings Pillar 3 together by comparing time integrators, constrained linkages, and five contact solvers.",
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
      title: "Membrane vs Bending Thickness Scaling",
      question:
        "If an engineer cuts a flat sheet-metal panel's wall thickness $t$ in half, how do its in-plane membrane rigidity $C$ and bending rigidity $D$ change?",
      options: [
        "Both $C$ and $D$ drop by a factor of `2x`.",
        "Membrane rigidity $C$ drops by `2x`, while bending rigidity $D$ collapses by `8x` ($t^3$).",
        "Membrane rigidity $C$ drops by `4x`, while bending rigidity $D$ stays unchanged.",
        "Membrane rigidity $C$ stays unchanged, while bending rigidity $D$ drops by `2x`."
      ],
      correctIndex: 1,
      hint: "Compare the exponent of $t$ inside $C = E t / (1 - \\nu^2)$ and $D = E t^3 / (12(1 - \\nu^2))$.",
      explanation:
        "Membrane rigidity scales linearly with $t$ while bending rigidity scales as $t^3$. Cutting thickness in half gives $(1/2)^3 = 1/8$ for bending resistance, explaining why thin sheets prefer folding over compression.",
      presetPatch: { mode: "crush", thicknessMm: 1.0, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.45 },
      visibleLayers: ["crushTube", "scalingCard"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q2",
      kicker: "Concept Check",
      title: "Effect of Imperfection in Southwell Buckling",
      question:
        "A slender pinned column starts with a small initial crooked bow $e_0$. According to Southwell's hyperbola $w(P) = e_0 / (P_{\\text{cr}}/P - 1)$, how does its extra sideways deflection $w(P)$ change when axial load rises from $0.5\\,P_{\\text{cr}}$ to $0.9\\,P_{\\text{cr}}$?",
      options: [
        "It stays strictly zero until $P$ reaches $1.0\\,P_{\\text{cr}}$.",
        "It shrinks toward zero because axial compression pulls the crooked bow straight.",
        "It multiplies ninefold, jumping from $1.0\\,e_0$ to $9.0\\,e_0$ due to hyperbolic amplification.",
        "It increases linearly from $0.5\\,e_0$ to $0.9\\,e_0$."
      ],
      correctIndex: 2,
      hint: "Evaluate $1 / (P_{\\text{cr}}/P - 1)$ at $P_{\\text{cr}}/P = 2$ and at $P_{\\text{cr}}/P = 10/9$.",
      explanation:
        "At $P = 0.5\\,P_{\\text{cr}}$, $w = e_0 / (2 - 1) = e_0$. At $P = 0.9\\,P_{\\text{cr}}$, $w = e_0 / (10/9 - 1) = 9\\,e_0$. This steep hyperbolic blowup explains premature buckling of real imperfect columns.",
      presetPatch: { mode: "buckling", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.88, strokeFrac: 0.58 },
      visibleLayers: ["bucklingCol", "southwellCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q3",
      kicker: "Concept Check",
      title: "Physical Origin of Plastic Fold Half-Wavelength",
      question:
        "What physical energy competition uniquely determines the accordion fold half-wavelength $H = 0.99\\,b^{2/3} t^{1/3}$ in a crushed square steel tube?",
      options: [
        "Gravitational weight balanced against air trapped inside the hollow box.",
        "Acoustic sound speed balanced against overall column length $L$.",
        "Poisson's ratio balanced against finite-element shear locking.",
        "Plastic hinge bending work (favoring long folds) balanced against toroidal corner stretching (favoring short folds)."
      ],
      correctIndex: 3,
      hint: "Ask what grows too costly if folds are infinitely short versus infinitely long.",
      explanation:
        "Very short folds require too many plastic bending hinges, while very long folds stretch huge strips of metal around the moving `90°` corners. Minimizing their sum fixes $H$ analytically.",
      presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.65 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q4",
      kicker: "Concept Check",
      title: "Why Crash Rails Target Progressive Folding",
      question:
        "Why do automotive safety engineers design front crash rails to collapse progressively in accordion lobes instead of buckling sideways as a whole column?",
      options: [
        "Progressive folding engages plastic hinges along the entire crush stroke, absorbing far more energy per unit mass under a steady force plateau.",
        "Global Euler buckling absorbs infinite kinetic energy without decelerating passengers.",
        "Accordion folding eliminates plastic yielding so the crash rail springs back undamaged.",
        "Progressive folding pushes Specific Energy Absorption down toward zero."
      ],
      correctIndex: 0,
      hint: "Compare the area under the sawtooth force-stroke plateau against a column whose force collapses after one sideways kink.",
      explanation:
        "Repeatedly forming plastic hinges sustains mean crush force $P_m$ across nearly the full stroke length, maximizing Specific Energy Absorption (`SEA`) while keeping peak cabin deceleration controlled.",
      presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.68 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q5",
      kicker: "Concept Check",
      title: "Improving Specific Energy Absorption (SEA)",
      question:
        "Given $\\text{SEA} \\approx P_m / (4\\rho b t)$ with $P_m \\propto \\sigma_0\\,t^{5/3} b^{1/3}$, which design change raises `SEA` (`kJ/kg`) most effectively?",
      options: [
        "Lowering alloy flow stress $\\sigma_0$ while doubling material density $\\rho$.",
        "Raising alloy flow stress $\\sigma_0$ and increasing the wall thickness-to-width ratio $(t/b)^{2/3}$.",
        "Thinning wall gauge $t$ while doubling section width $b$.",
        "Shortening the stroke so no folds can initiate."
      ],
      correctIndex: 1,
      hint: "Cancel $t$ and $b$ in $(t^{5/3} b^{1/3}) / (b t)$ to see how `SEA` scales with $t/b$.",
      explanation:
        "Dividing $P_m$ by mass per unit length $4\\rho b t$ simplifies to $\\text{SEA} \\propto (\\sigma_0 / \\rho)(t/b)^{2/3}$, rewarding high strength-to-weight alloys and stockier wall proportions.",
      presetPatch: { mode: "crush", thicknessMm: 2.2, widthMm: 50, sigmaYMpa: 420, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.65 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideId: "intro-1-hook",
      title: "Progressive Axial Crushing and Crashworthiness Metrics",
      category: "theory",
      markdown:
        "A crash energy absorber must dissipate kinetic energy $E_0 = \\int_0^{\\delta_{\\max}} F(s)\\,ds$ while capping peak initial buckling load $F_{\\text{peak}}$ below occupant injury thresholds [@wierzbicki1983]. Engineers quantify pulse uniformity via **crush force efficiency** $\\text{CFE} = P_m / F_{\\text{peak}}$ and often stamp small corner beads (**crush initiators**) near the front end to lower $F_{\\text{peak}}$ and guarantee progressive folding rather than Euler snapping.",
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
        "Whether a square rail crushes progressively or kinks globally depends on the slenderness ratio $L/b$ versus wall ratio $b/t$ [@wierzbicki1983]. Short, stocky tubes favor local progressive folding, whereas very long tubes hit global Euler buckling first. Automotive designers enforce strict $L/b$ bounds and add internal baffles or trigger dimples to keep collapse inside the progressive folding zone.",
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
