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
      body: "On screen, the left panel shows a hollow square steel crash tube folding under a descending rigid plate, while the right panel traces its orange force-stroke curve with a green shaded area showing **absorbed impact work** (`∫ F(s) ds`) around a blue dashed average crushing force. Front car crash rails crumple in tidy accordion lobes rather than snapping sideways like a soda straw, absorbing impact energy steadily to protect passengers.",
      callout: "Watch the steel tube collapse into stacked plastic hinge lobes while the green shaded area accumulates absorbed crash work.",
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
      title: "Why Membrane Stiffness Scales as t and Bending as t³",
      body: "Flat paper resists tearing yet curls easily between two fingers. For steel (`E = 210 GPa` stiffness, `ν = 0.30` Poisson bulge), stretching membrane rigidity `C = E t / (1 - ν²)` (in `kN/mm`) scales as thickness `t`, while bending rigidity `D = E t³ / (12(1 - ν²))` (in `N·m` = `N·mm²/mm`) comes from integrating `∫ z² dz = t³/12` across the wall thickness: outer skins carry far more bending leverage than the center line! Because `D/C = t²/12` shrinks quadratically, thin sheets choose **inextensional folding** (curling like paper without stretching).",
      callout: "Halving wall thickness t cuts stretching resistance 2× yet collapses bending resistance 8×, driving thin walls to fold.",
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
      title: "Pinned Columns, Euler Buckling, and Initial Imperfection e₀",
      body: "An ideally straight column of length `L` and cross-section moment of inertia `I` supported on **pinned-pinned** ends (the two slate circles let ends rotate freely) stays vertical until load reaches `P_cr = π² E I / L²`, a sharp **bifurcation** (fork between left and right). Real columns always start with a tiny crooked bow `e₀` (dashed gray curve). As load `P` nears `P_cr`, Southwell's hyperbola `w(P) = e₀ / (P_cr/P − 1)` amplifies total sideways bend `e₀ + w(P)` (solid orange curve), collapsing the column early.",
      callout: "Pinned ends allow free end rotation; tiny initial bows e₀ bend the sharp Euler fork into smooth early runaway deflection.",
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
      title: "Plastic Hinge Moment M_p and Toroidal Corner Stretching",
      body: "In a square crush tube of width `b`, orange dots mark **plastic hinge** lines where steel yields at **flow stress `σ₀`** (average plastic stress during folding). Across thickness `t`, the outer half pulls at `+σ₀` and the inner half pushes at `−σ₀`, two force blocks `σ₀(t/2)` separated by lever arm `t/2`, giving hinge moment **`M_p = ¼ σ₀ t²`** in **`N·mm/mm`** (moment per millimeter of crease width!). Short folds bend too many hinges, while long folds stretch too much metal around the 90° **toroidal corners**; minimizing total work locks fold half-wavelength `H = 0.99 b^(2/3) t^(1/3)`.",
      callout: "Balancing plastic hinge bending M_p = ¼ σ₀ t² against 90° corner stretching uniquely fixes fold spacing H.",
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
      title: "Mean Crush Force P_m and Specific Energy Absorption (SEA)",
      body: "Each forming accordion lobe creates a sawtooth peak and valley on the orange force-stroke curve oscillating around **mean crush force `P_m = 13.06 σ₀ t^(5/3) b^(1/3)`** (blue dashed line). The green shaded area under the curve equals absorbed crash energy `∫ F(s) ds`, and dividing by crushed wall mass gives **Specific Energy Absorption `SEA = P_m / (4 ρ b t)`** in `kJ/kg`. Engineers maximize `SEA` to protect occupants while keeping car structures lightweight.",
      callout: "Higher flow stress σ₀ and stockier t/b ratios raise SEA (kJ/kg), providing an exact analytical benchmark for crash FEA.",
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
      title: "Thin-Shell Membrane (t) vs Bending (t³)",
      body: "We open this thin-shell arc by comparing how metal walls resist stretching versus curving. Membrane rigidity `C = E t / (1 - ν²)` (in `kN/mm`) resists in-plane pull and scales linearly with thickness `t`, while bending rigidity `D = E t³ / (12(1 - ν²))` (in `N·m` = `N·mm²/mm`) comes from `∫ z² dz` across thickness and scales as `t³`. Halve wall thickness to `1.0 mm` and watch the orange bending bar collapse eightfold.",
      tryPrompt:
        "Reduce **Wall Thickness t** from 2.0 mm down to ≤ 1.0 mm and compare the blue C ~ t and orange D ~ t³ bars.",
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
        prompt: "Reduce Wall Thickness t ≤ 1.0 mm so bending rigidity D drops ≤ 0.125x",
        check: (_sim, params) => Number(params.thicknessMm ?? 2.0) <= 1.0,
        progressText: (_sim, params) => {
          const tNow = Number(params.thicknessMm ?? 2.0);
          const dRatio = Math.pow(tNow / 2.0, 3);
          return `t = ${tNow.toFixed(1)} / 1.0 mm · C = ${(tNow / 2.0).toFixed(2)}x · D = ${dRatio.toFixed(3)}x`;
        },
        insight:
          "Because D/C = t²/12 shrinks quadratically, thin panels buckle and fold instead of carrying compressive membrane strain."
      },
      takeaway:
        "Shell bending stiffness scales as t³ while membrane stiffness scales as t, driving thin rails toward local inextensional folding.",
      whyExplanation:
        "Halving the wall thickness dropped bending rigidity eightfold while membrane stiffness only halved, proving why thin automotive shells buckle into folds rather than compressing uniformly. This cubic bending gap governs shell stability and sets the characteristic wavelength of every crease.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Kirchhoff-Love Shell Rigidities",
        formula:
          "C = \\frac{E\\,t}{1 - \\nu^2}, \\qquad D = \\frac{E\\,t^3}{12(1 - \\nu^2)}, \\qquad \\frac{D}{C} = \\frac{t^2}{12}",
        note: "Halving thickness $t$ cuts axial membrane rigidity $C$ by $2\\times$ but collapses bending rigidity $D$ by $8\\times$ [@hughes2000fem].",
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
          body: "Step 1 showed that thin walls resist bending far more weakly than stretching (`D ~ t³` vs `C ~ t`). Now push down on a **pinned-pinned** slender column (the two slate pin circles allow free end rotation): an ideal straight strut stays vertical until load `P` hits Euler's critical limit `P_cr = π² E I / L²`. Real columns always start with a tiny crookedness `e₀` (dashed gray curve), turning that sharp fork into Southwell's smooth hyperbola `w(P) = e₀ / (P_cr/P - 1)` for total sideways shape `e₀ + w(P)` (solid orange curve).",
          callout: "Small manufacturing bows e₀ remove ideal bifurcation and trigger large sideways deflection before P ever reaches P_cr.",
          presetPatch: { mode: "buckling", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.65, strokeFrac: 0.58 },
          visibleLayers: ["bucklingCol", "southwellCurve"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Because thin walls bend far more easily than they squash, slender columns under compression risk sudden sideways collapse. Euler-Southwell buckling shows how a tiny initial bow `e₀` (dashed gray) amplifies into `e₀ + w(P)` (solid orange) as load `P` nears `P_cr`. Drag the load handle past `85%` on the right curve and watch the orange column bow sharply away from its dashed outline.",
      tryPrompt:
        "Drag **P / P_cr** to ≥ 85% (or raise **Initial Imperfection e₀**) to observe hyperbolic Southwell lateral growth.",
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
        prompt: "Push Axial Load P / P_cr ≥ 85% (or Southwell deflection w(P) ≥ 5.5 mm)",
        check: (_sim, params) =>
          Number(params.loadFrac ?? 0.45) >= 0.85 || evalBuckling(params).southwellDeflectionMm >= 5.5,
        progressText: (_sim, params) => {
          const b = evalBuckling(params);
          return `P / P_cr = ${(b.loadRatio * 100).toFixed(0)}% · w(P) = ${b.southwellDeflectionMm.toFixed(2)} mm`;
        },
        insight:
          "Geometric imperfection eliminates sharp bifurcation and triggers rapid lateral runaway well before P reaches P_cr."
      },
      takeaway:
        "Initial imperfections amplify along Southwell's hyperbola w(P) = e₀ / (P_cr/P - 1), collapsing slender columns before ideal Euler buckling.",
      whyExplanation:
        "Pushing axial load near Euler's critical threshold amplified a tiny initial bow into huge sideways deflection along Southwell's hyperbola. Real structural frames and trusses fail early because of small geometric imperfections, making imperfection knockdown factors essential in structural design.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Euler-Southwell Amplification",
        formula:
          "P_{\\text{cr}} = \\frac{\\pi^2 E I}{L^2}, \\qquad w(P) = \\frac{e_0}{P_{\\text{cr}} / P - 1}",
        note: "As $P \\to P_{\\text{cr}}$, any nonzero crookedness $e_0$ drives lateral deflection toward divergence [@simo1998].",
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
          body: "Sideways Euler buckling absorbs very little energy because a column folds once and gives up. In a hollow square crash can, corner edges force each wall to fold inward and outward in repeating lobes instead. Balancing plastic hinge bending work (moment `M_p = ¼ σ₀ t²` in `N·mm/mm`) against **toroidal corner stretching** (stretching steel around each 90° moving corner knuckle) uniquely fixes fold half-wavelength `H = 0.99 b^(2/3) t^(1/3)`.",
          callout: "Controlled progressive folding forces steel to yield repeatedly over the full crush stroke instead of snapping once.",
          presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.4 },
          visibleLayers: ["crushTube", "forceCurve"],
          focusHandles: [],
          hudIndices: [0, 1],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Instead of letting a rail snap sideways like a column, crash engineers trigger controlled accordion folding. Each orange dot is a plastic hinge line (`M_p = ¼ σ₀ t²`) where steel yields in bending while 90° corners stretch toroidally, fixing fold half-wavelength `H`. Drag the top platen down past `65%` stroke to stack hinge lobes on the tube and trace the green absorbed-work area on the right.",
      tryPrompt:
        "Drag the **Stroke** platen downward past 65% (or press **Play**) to form multiple plastic hinge lobes.",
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
        prompt: "Compress the crush-can to at least 65% stroke to generate ≥ 4 progressive folds",
        check: (_sim, params) => Number(params.strokeFrac ?? 0.15) >= 0.65,
        progressText: (_sim, params) => {
          const c = evalCrush(params);
          return `Stroke ${(Number(params.strokeFrac ?? 0.15) * 100).toFixed(0)}% / 65% · Folds = ${c.numFoldsFormed.toFixed(1)} · H = ${c.foldHalfWavelengthH.toFixed(1)} mm`;
        },
        insight:
          "Balancing plastic hinge bending work M_p against extensional corner stretching locks in the fold half-wavelength H."
      },
      takeaway:
        "Progressive super-folding balances plastic hinge bending with corner stretching to fix fold wavelength H and mean plateau force P_m.",
      whyExplanation:
        "Compressing the tube generated periodic accordion lobes whose wavelength balances hinge bending against corner stretching, producing the sawtooth force plateau on the right. Wierzbicki's super-folding relation lets engineers predict fold spacing and mean crushing force analytically before running full nonlinear FEA.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Wierzbicki Super-Folding Wavelength",
        formula:
          "M_p = \\tfrac{1}{4}\\sigma_0\\,t^2, \\qquad H = 0.99\\,b^{2/3}\\,t^{1/3}",
        note: "Minimizing dissipated plastic energy per fold cycle $2H$ sets the sawtooth lobe period in square automotive crash cans [@wierzbicki1983].",
        citations: ["wierzbicki1983"]
      }
    },
    {
      id: "crush-force-sea",
      title: "Mean Crush Force P_m & Specific Energy Absorption",
      body: "Those sawtooth force peaks oscillate around a steady mean force `P_m = 13.06 σ₀ t^(5/3) b^(1/3)`, whose green shaded area underneath measures total energy absorbed. Specific Energy Absorption (`SEA`) divides that absorbed crash work by tube mass, telling engineers how efficiently a rail protects passengers per kilogram. Raise flow stress `σ₀` and wall thickness `t` to push `SEA` past `18 kJ/kg`.",
      tryPrompt:
        "Raise **Flow Stress σ₀** and **Wall Thickness t** until SEA ≥ 18.0 kJ/kg, then answer the Concept Check.",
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
        prompt: "Raise σ₀ and/or thickness t until Specific Energy Absorption SEA ≥ 18.0 kJ/kg",
        check: (_sim, params) => evalCrush(params).seaKjPerKg >= 18.0,
        progressText: (_sim, params) => {
          const c = evalCrush(params);
          return `SEA = ${c.seaKjPerKg.toFixed(1)} / 18.0 kJ/kg · P_m = ${c.meanCrushForceKn.toFixed(1)} kN`;
        },
        insight:
          "Higher flow stress σ₀ and stockier t/b ratios raise specific energy absorption per unit mass."
      },
      microCheck: {
        question:
          "According to Wierzbicki-Abramowicz super-folding theory, if you double wall thickness t while keeping width b and flow stress fixed, by what factor does mean crushing force P_m increase?",
        options: [
          "2¹ = 2.00×",
          "2^(5/3) ≈ 3.17×",
          "2² = 4.00×",
          "2³ = 8.00×"
        ],
        correctIndex: 1,
        hint: "Combine hinge moment M_p ~ t² with fold wavelength H ~ t^(1/3) inside P_m = 13.06 σ₀ t^(5/3) b^(1/3).",
        explanation:
          "Mean crushing force scales as t^(5/3) b^(1/3) because hinge bending energy scales with t² while fold wavelength H scales with t^(1/3), giving 2^(5/3) ≈ 3.17× [@wierzbicki1983]."
      },
      takeaway:
        "Mean crush force scales as t^(5/3) b^(1/3), providing an exact analytical energy-absorption benchmark for structural and neural crash models.",
      whyExplanation:
        "Raising flow stress and wall thickness boosted Specific Energy Absorption by increasing the mean crushing force faster than added steel mass. These exact Wierzbicki scaling laws anchor lightweight automotive crashworthiness design, balancing peak deceleration against structural mass.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Mean Crush Force P_m & SEA",
        formula:
          "P_m = 13.06\\,\\sigma_0\\,t^{5/3}\\,b^{1/3}, \\qquad \\text{SEA} \\approx \\frac{P_m}{4\\,\\rho\\,b\\,t}",
        note: "Full-car neural surrogates such as `CarCrashNet` and `Crashtral` must preserve millimeter hinge creases so predicted energy matches analytical `SEA` bounds [@wierzbicki1983; @carcrashnet2026; @crashtral2026].",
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
        "If an engineer halves a flat sheet metal panel's wall thickness t, how do its membrane stretching rigidity C and bending rigidity D change?",
      options: [
        "Both C and D drop by a factor of 2.",
        "C drops by 2x, while bending rigidity D collapses by 8x (t^3).",
        "C drops by 4x, while D stays constant.",
        "C stays unchanged, while D drops by 2x."
      ],
      correctIndex: 1,
      hint: "Compare the exponents of t inside C = E*t / (1-ν^2) and D = E*t^3 / (12*(1-ν^2)).",
      explanation:
        "Membrane rigidity scales linearly with t while bending rigidity scales as t^3, so (0.5)^3 = 1/8 explains why thin panels prefer folding over compression.",
      presetPatch: { mode: "crush", thicknessMm: 1.0, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.45 },
      visibleLayers: ["crushTube", "scalingCard"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q2",
      kicker: "Concept Check",
      title: "Effect of Imperfection e_0 in Southwell Buckling",
      question:
        "In a slender column carrying a small initial crookedness e_0, what happens to lateral deflection w(P) = e_0 / (P_cr / P - 1) as downward load P increases from 0.5 * P_cr to 0.9 * P_cr?",
      options: [
        "It stays exactly zero until P reaches 1.0 * P_cr.",
        "It drops linearly toward zero because compression straightens the column.",
        "It multiplies ninefold (from 1.0 * e_0 to 9.0 * e_0) due to hyperbolic amplification.",
        "It doubles linearly from 0.5 * e_0 to 1.0 * e_0."
      ],
      correctIndex: 2,
      hint: "Plug P_cr / P = 2.0 and P_cr / P = 10/9 into 1 / (P_cr / P - 1).",
      explanation:
        "At P = 0.5 * P_cr, w = e_0 / (2 - 1) = e_0. At P = 0.9 * P_cr, w = e_0 / (1.111 - 1) = 9 * e_0, illustrating rapid premature collapse.",
      presetPatch: { mode: "buckling", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.88, strokeFrac: 0.58 },
      visibleLayers: ["bucklingCol", "southwellCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q3",
      kicker: "Concept Check",
      title: "Physical Meaning of Plastic Fold Half-Wavelength H",
      question:
        "What physical competition fixes the periodic accordion fold spacing H = 0.99 * b^(2/3) * t^(1/3) in a crushed square tube?",
      options: [
        "Gravity balanced against aerodynamic drag inside the tube.",
        "Acoustic sound speed balanced against column length L.",
        "Poisson's ratio balanced against elastic shear locking.",
        "Plastic hinge bending work (favoring long folds) balanced against corner extensional stretching (favoring short folds)."
      ],
      correctIndex: 3,
      hint: "Think about what happens to bending energy versus corner membrane stretching if you try to make folds infinitely short or infinitely long.",
      explanation:
        "Wierzbicki-Abramowicz minimizes total dissipated plastic work per cycle by trading bending rotation at hinge lines against toroidal stretching at corners.",
      presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.65 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q4",
      kicker: "Concept Check",
      title: "Why Crash Rails Target Progressive Folding",
      question:
        "Why do automotive safety engineers design front crash cans to crush progressively into accordion lobes instead of buckling sideways globally?",
      options: [
        "Progressive folding engages plastic hinges along the entire crush stroke, absorbing far more energy per unit mass under a controlled force plateau.",
        "Global Euler buckling absorbs infinite energy without decelerating the cabin.",
        "Accordion lobes eliminate all plastic deformation so rails stay reusable.",
        "Progressive folding lowers Specific Energy Absorption (SEA) to near zero."
      ],
      correctIndex: 0,
      hint: "Compare the area under the sawtooth force-stroke curve with a column that gives out after one bend.",
      explanation:
        "Repeatedly forming plastic hinges sustains mean crush force P_m across most of the tube length, maximizing Specific Energy Absorption (SEA) safely.",
      presetPatch: { mode: "crush", thicknessMm: 1.5, widthMm: 60, sigmaYMpa: 300, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.68 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab35-q5",
      kicker: "Concept Check",
      title: "Improving Specific Energy Absorption (SEA)",
      question:
        "Based on SEA ≈ P_m / (4 * ρ * b * t) with P_m ~ σ_0 * t^(5/3) * b^(1/3), which combination increases SEA (kJ/kg) most directly?",
      options: [
        "Lowering alloy flow stress σ_0 while doubling density ρ.",
        "Raising alloy flow stress σ_0 and increasing wall thickness-to-width ratio (t / b)^(2/3).",
        "Making the tube walls thinner while doubling tube width b.",
        "Reducing stroke distance so no folds form."
      ],
      correctIndex: 1,
      hint: "Simplify (t^(5/3) * b^(1/3)) / (b * t) to find how SEA scales with t / b.",
      explanation:
        "Dividing P_m by linear mass 4*ρ*b*t cancels down to SEA ~ (σ_0 / ρ) * (t / b)^(2/3), favoring stronger lightweight alloys and stockier walls.",
      presetPatch: { mode: "crush", thicknessMm: 2.2, widthMm: 50, sigmaYMpa: 420, imperfectionMm: 1.2, loadFrac: 0.6, strokeFrac: 0.65 },
      visibleLayers: ["crushTube", "forceCurve"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-shell-rigidity",
      title: "Kirchhoff-Love Shell Membrane vs Bending",
      category: "theory",
      markdown:
        "Thin shell theory separates in-plane membrane resultants $\\mathbf{N} = C\\,\\boldsymbol{\\varepsilon}$ from bending moments $\\mathbf{M} = D\\,\\boldsymbol{\\kappa}$ [@hughes2000fem]. Because $D/C = t^2/12$, thin automotive panels strongly prefer isometric inextensional folding over stretching.",
      formula:
        "C = \\frac{E t}{1 - \\nu^2}, \\qquad D = \\frac{E t^3}{12(1 - \\nu^2)}, \\qquad w(P) = \\frac{e_0}{P_{\\text{cr}}/P - 1}",
      citations: ["hughes2000fem", "simo1998"]
    },
    {
      id: "dd-wierzbicki",
      title: "Wierzbicki-Abramowicz Super-Folding Element",
      category: "theory",
      markdown:
        "Minimizing total internal energy dissipation (traveling toroidal corners + stationary horizontal hinge lines of capacity $M_p = 0.25\\sigma_0 t^2$) over one fold wavelength $2H$ determines both $H$ and $P_m$ analytically [@wierzbicki1983].",
      formula:
        "M_p = \\frac{1}{4}\\sigma_0 t^2, \\quad H = 0.99\\,b^{2/3} t^{1/3}, \\quad P_m = 13.06\\,\\sigma_0\\,t^{5/3} b^{1/3}",
      citations: ["wierzbicki1983"]
    },
    {
      id: "dd-crash-ml",
      title: "Crashworthiness Surrogates & Buckling Fidelity",
      category: "systems",
      markdown:
        "Data-driven crash surrogates [@carcrashnet2026; @crashtral2026] must resolve millimeter-scale hinge folds over hundreds of milliseconds; checking learned crush force curves against Wierzbicki's $P_m$ prevents nonphysical energy dissipation drift.",
      formula:
        "\\text{SEA} = \\frac{\\int_0^{\\delta_{\\max}} F(s)\\,ds}{\\rho\\,A_{\\text{wall}}\\,L} \\approx \\frac{P_m}{4\\,\\rho\\,b\\,t}",
      citations: ["carcrashnet2026", "crashtral2026"]
    }
  ]
};
