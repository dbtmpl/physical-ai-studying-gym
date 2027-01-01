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
  computeMohrCircle,
  solveCantileverQ4,
  type CantileverQ4Result,
  type MohrCircleResult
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

export interface Lab34Sim {
  thetaDeg: number;
  // Cached Q4 sweep curve for current slenderness so draw() stays fast
  cachedSlenderness: number;
  nuSweep: { nu: number; fullNorm: number; sriNorm: number }[];
  lastShowRight: boolean;
}

function buildNuSweep(slenderness: number): { nu: number; fullNorm: number; sriNorm: number }[] {
  const nus = [0, 0.1, 0.2, 0.3, 0.38, 0.43, 0.46, 0.48, 0.492, 0.499];
  return nus.map((nu) => {
    const res = solveCantileverQ4({
      length: slenderness,
      thickness: 1.0,
      youngModulus: 10000,
      nu,
      tipLoad: 1.0,
      nx: 4,
      ny: 2
    });
    return {
      nu,
      fullNorm: res.fullQ4.normalizedDeflection,
      sriNorm: res.sriQ4.normalizedDeflection
    };
  });
}

function getMohrGeometry(safe: SafeRect, showRight = true) {
  const layout = computeResponsiveTwoPanels(safe, true, showRight, {
    pad: 14,
    gap: 10,
    leftFrac: 0.46,
    topFrac: 0.5,
    minSideBySideW: 540
  });
  return {
    left: layout.left,
    right: layout.right,
    stacked: layout.stacked
  };
}

function getMohrCircleTransform(
  rightInner: SafeRect,
  _mohr: MohrCircleResult,
  _mohrBase: MohrCircleResult
) {
  const maxAbsSigma = 280;
  const maxR = 140;
  const scale = clamp(
    Math.min(
      (rightInner.w * 0.4) / maxAbsSigma,
      (rightInner.h * 0.36) / maxR
    ),
    0.24,
    2.4
  );
  const ox = rightInner.cx;
  const oy = rightInner.cy + 4;
  return { ox, oy, scale };
}

function evalMohr(sim: Lab34Sim, params: LabParams): MohrCircleResult {
  return computeMohrCircle({
    sigmaXx: Number(params.sigmaXx ?? 80),
    sigmaYy: Number(params.sigmaYy ?? 20),
    tauXy: Number(params.tauXy ?? 35),
    thetaDeg: sim.thetaDeg,
    hydrostaticP: Number(params.hydrostaticP ?? 0),
    mode: "plane_stress"
  });
}

function evalCantilever(params: LabParams): CantileverQ4Result {
  const slenderness = Number(params.slenderness ?? 12);
  const nu = Number(params.nu ?? 0.3);
  return solveCantileverQ4({
    length: slenderness,
    thickness: 1.0,
    youngModulus: 10000,
    nu,
    tipLoad: 1.0,
    nx: 4,
    ny: 2
  });
}

const Lab34Inspector: React.FC<LabInspectorProps<Lab34Sim>> = ({
  sim,
  params
}) => {
  const mode = String(params.mode ?? "mohr");

  if (mode === "locking") {
    const q4 = evalCantilever(params);
    const nu = Number(params.nu ?? 0.3);
    const slenderness = Number(params.slenderness ?? 12);
    const fullPct = clamp(q4.fullQ4.normalizedDeflection * 100, 0, 140);
    const sriPct = clamp(q4.sriQ4.normalizedDeflection * 100, 0, 140);

    const W = 276;
    const H = 136;
    const barX = 16;
    const barMaxW = W - 32;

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
            y: 17,
            fontSize: 10,
            fontWeight: 700,
            fill: PALETTE.ink,
            fontFamily: "ui-monospace, monospace"
          },
          `Tip Deflection / Timoshenko (L/t=${slenderness.toFixed(0)}, ν=${nu.toFixed(3)})`
        ),
        // Analytical 100% dashed vertical guide
        h("line", {
          x1: barX + (100 / 130) * barMaxW,
          y1: 28,
          x2: barX + (100 / 130) * barMaxW,
          y2: 112,
          stroke: PALETTE.ink,
          strokeDasharray: "3 3",
          strokeWidth: 1.4
        }),
        h(
          "text",
          {
            x: barX + (100 / 130) * barMaxW,
            y: 125,
            textAnchor: "middle",
            fontSize: 9,
            fill: PALETTE.sub,
            fontFamily: "ui-monospace, monospace"
          },
          "100% Exact"
        ),
        // SRI bar
        h(
          "text",
          { x: barX, y: 40, fontSize: 10, fontWeight: 600, fill: PALETTE.green },
          `SRI / B-bar Q4: ${(q4.sriQ4.normalizedDeflection * 100).toFixed(1)}%`
        ),
        h("rect", {
          x: barX,
          y: 45,
          width: barMaxW,
          height: 14,
          rx: 7,
          fill: PALETTE.soft,
          stroke: PALETTE.line
        }),
        h("rect", {
          x: barX,
          y: 45,
          width: Math.max(4, (clamp(sriPct, 0, 130) / 130) * barMaxW),
          height: 14,
          rx: 7,
          fill: PALETTE.green
        }),
        // Full 2×2 Q4 bar
        h(
          "text",
          { x: barX, y: 80, fontSize: 10, fontWeight: 600, fill: PALETTE.red },
          `Full 2×2 Q4: ${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}%`
        ),
        h("rect", {
          x: barX,
          y: 85,
          width: barMaxW,
          height: 14,
          rx: 7,
          fill: PALETTE.soft,
          stroke: PALETTE.line
        }),
        h("rect", {
          x: barX,
          y: 85,
          width: Math.max(3, (clamp(fullPct, 0, 130) / 130) * barMaxW),
          height: 14,
          rx: 7,
          fill: fullPct < 45 ? PALETTE.red : PALETTE.orange
        })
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
          h("span", null, "Locking Stiffness Inflation (K_full / K_SRI)"),
          h(
            "b",
            { style: { color: q4.lockingStiffnessRatio > 3 ? PALETTE.red : PALETTE.ink } },
            `${q4.lockingStiffnessRatio.toFixed(1)}x`
          )
        ),
        h(
          "div",
          { style: { display: "flex", justifyContent: "space-between" } },
          h("span", null, "Bending vs Shear Share"),
          h(
            "b",
            { style: { color: PALETTE.blue } },
            `${(
              (q4.eulerBernoulliDeflection / q4.analyticalTipDeflection) *
              100
            ).toFixed(1)}% / ${(
              (q4.shearDeflection / q4.analyticalTipDeflection) *
              100
            ).toFixed(1)}%`
          )
        )
      )
    );
  }

  // Stress & Mohr Circle Inspector
  const m = evalMohr(sim, params);
  const p = Number(params.hydrostaticP ?? 0);
  const mBase = computeMohrCircle({
    sigmaXx: Number(params.sigmaXx ?? 80),
    sigmaYy: Number(params.sigmaYy ?? 20),
    tauXy: Number(params.tauXy ?? 35),
    thetaDeg: sim.thetaDeg,
    hydrostaticP: 0
  });

  const W = 276;
  const H = 138;
  const midX = W * 0.5;
  const sigScale = 0.55;
  const meanBarW = Math.abs(m.sigmaMean) < 1e-3 ? 0 : Math.abs(clamp(m.sigmaMean * sigScale, -110, 110));
  const vmBarW = m.vonMises < 1e-3 ? 0 : clamp(m.vonMises * 0.95, 0, W - 28);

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
        "Hydrostatic vs Deviatoric Split"
      ),
      h("line", { x1: midX, y1: 24, x2: midX, y2: 88, stroke: PALETTE.line }),
      // Mean stress bar (shifts by -p)
      h(
        "text",
        { x: 12, y: 36, fontSize: 9.5, fill: PALETTE.purple, fontWeight: 600 },
        `Mean σ_m = ${m.sigmaMean.toFixed(1)} MPa (p = ${p.toFixed(0)})`
      ),
      h("rect", {
        x: m.sigmaMean >= 0 ? midX : midX + clamp(m.sigmaMean * sigScale, -110, 0),
        y: 42,
        width: meanBarW,
        height: 12,
        rx: 4,
        fill: PALETTE.purple
      }),
      // von Mises bar (strictly invariant to p!)
      h(
        "text",
        { x: 12, y: 74, fontSize: 9.5, fill: PALETTE.green, fontWeight: 600 },
        `von Mises √(3 J₂) = ${m.vonMises.toFixed(2)} MPa (Invariant!)`
      ),
      h("rect", {
        x: 14,
        y: 80,
        width: vmBarW,
        height: 12,
        rx: 4,
        fill: PALETTE.green
      }),
      // Compare against p=0 baseline
      h(
        "text",
        {
          x: 12,
          y: 112,
          fontSize: 9.5,
          fill: PALETTE.sub,
          fontFamily: "ui-monospace, monospace"
        },
        `J₂(p=${p.toFixed(0)})=${m.J2.toFixed(1)} == J₂(p=0)=${mBase.J2.toFixed(1)}`
      ),
      h(
        "text",
        {
          x: 12,
          y: 127,
          fontSize: 9.5,
          fill: PALETTE.blue,
          fontFamily: "ui-monospace, monospace"
        },
        `θ_p=${m.thetaPrincipalDeg.toFixed(1)}° | R=τ_max=${m.radius.toFixed(1)} MPa`
      )
    )
  );
};

export const lab34MohrLocking: LabDefinition<Lab34Sim> = {
  slug: "stress-mohr-poisson-locking",
  code: "3.4",
  pillarId: "pillar3",
  title: "Cauchy Stress, Mohr's Circle & Q4 Locking",
  shortTitle: "Mohr Circle & Q4 Locking",
  subtitle:
    "2D traction cut-plane rotation, hydrostatic-deviatoric J₂ invariance, and Q4 finite-element shear/volumetric locking vs SRI/B-bar.",
  tags: ["Physics Theory", "Foundational"],
  previewKind: "mohr",
  controlsSummary:
    "Drag cut angle θ or Mohr circle point/center in Stress mode; drag beam slenderness or Poisson ν in Locking mode.",
  landmarkPapers: ["hughes2000fem", "simo1998", "acary2008"],
  hasTransport: false,
  introPages: [
    {
      id: "intro-0-overview",
      kicker: "Big Picture",
      title: "Overview: Mohr Circle & Q4 Locking",
      body: "Pull straight on a piece of chalk or a steel bar, and cracks still form along a `45°` diagonal where sliding shear peaks. In this lab, you will explore how internal stress rotates with the angle of your cut plane, why uniform ocean pressure never dents ductile steel, and why naive finite-element beams freeze up artificially stiff until selective integration cures them.",
      callout: "2D traction cut-plane rotation, hydrostatic-deviatoric J₂ invariance, and Q4 finite-element shear/volumetric locking vs SRI/B-bar.",
      camera: { scale: 1.01 }
    },
    {
      id: "intro-1-hook",
      kicker: "Stress & Elasticity",
      title: "Why Internal Forces Depend on How You Slice a Beam",
      body: "Inside any loaded solid, the internal force per unit area on an imaginary cut plane is called **traction** $\\mathbf{t}$, and it changes whenever you tilt the slice. Engineers package a point's full internal state into a symmetric `2×2` **Cauchy stress matrix** $\\boldsymbol{\\sigma}$ containing normal pull or push ($\\sigma_{xx}, \\sigma_{yy}$) and sideways shear ($\\tau_{xy}$), measured in megapascals (`MPa`).\n\nLook at the canvas right now. A purple cut plane slices a loaded steel square at angle $\\theta$ with outward unit normal $\\mathbf{n}(\\theta)$. Multiplying $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ splits green traction $\\mathbf{t}$ into blue normal pull $\\sigma_n$ across the cut and orange sliding shear $\\tau_n$ along it, alongside the dashed principal axis $\\theta_p$. Next, we map every cut angle at once onto a single circle.",
      callout: "One Cauchy stress matrix at a single point yields different normal and shear tractions depending on your cut-plane angle $\\theta$.",
      presetPatch: {
        mode: "mohr",
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0,
        nu: 0.3,
        slenderness: 12
      },
      visibleLayers: ["cauchy"],
      focusHandles: [],
      hudIndices: [0, 1, 2],
      autoPlay: false,
      camera: { scale: 1.14, nx: 0.5, ny: 0.52 }
    },
    {
      id: "intro-2-mohr-2theta",
      kicker: "Visual Guide",
      title: "Mohr's Circle, the 2-Theta Factor, and Downward Shear Axis",
      body: "Slide 1 showed how tilting a physical slice swaps normal pull $\\sigma_n$ for sliding shear $\\tau_n$. Instead of multiplying matrices at every angle, engineers plot every $(\\sigma_n, \\tau_n)$ pair at once on **Mohr's circle** (right panel). Its center sits at average normal stress $C = \\frac{1}{2}(\\sigma_{xx} + \\sigma_{yy})$, and its radius equals the maximum possible shear $R = \\tau_{\\max}$.\n\nTwo geometric rules make Mohr's circle effortless to read. First, turning the physical cut plane by $\\theta$ sweeps **twice as fast** ($2\\theta$) around the circle. Gut-check a `90°` turn onto the perpendicular face: $2\\theta = 180^\\circ$, jumping straight across a diameter to the opposite side!\n\nSecond, notice $+\\tau_n$ points **downward** on the vertical axis. That classical convention keeps counterclockwise physical turns synchronized with counterclockwise sweeps around the circle. Where the circle crosses the horizontal axis ($\\tau_n = 0$), you find the **principal stresses** $(\\sigma_1, \\sigma_2)$ carrying pure tension or compression with zero shear. Next, we see what happens when uniform water pressure squeezes all faces equally.",
      callout: "Drawing $+\\tau_n$ downward keeps counterclockwise cut rotation $\\theta$ synchronized with counterclockwise $2\\theta$ motion around Mohr's circle.",
      presetPatch: {
        mode: "mohr",
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0,
        nu: 0.3,
        slenderness: 12
      },
      visibleLayers: ["cauchy", "mohr"],
      focusHandles: [],
      hudIndices: [0, 1, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-3-hydrostatic",
      kicker: "Yield Invariance",
      title: "Hydrostatic Pressure vs Deviatoric Shear Distortion",
      body: "Slide 2 mapped every normal and shear component onto Mohr's circle. Now imagine sinking a solid steel block to the bottom of the Mariana Trench under `110 MPa` of all-around ocean pressure. Even under that crushing load, ductile steel shrinks slightly yet never bends permanently, because metal crystal planes slip only under shape-changing shear differences.\n\nWatch what uniform **hydrostatic pressure** $-p\\mathbf{I}$ does on the right panel: it shifts every normal stress equally leftward, sliding Mohr's circle horizontally without changing its radius $R$ at all. Subtracting mean stress $\\sigma_m$ isolates the shape-distorting **deviatoric stress** $\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}$.\n\nIts intensity is tracked by $J_2 = \\frac{1}{2}\\mathbf{s}:\\mathbf{s}$ (half the sum of squared entries of $\\mathbf{s}$) and the **von Mises stress** $\\sigma_{\\text{vM}} = \\sqrt{3 J_2}$. Gut-check pure underwater pressure ($\\sigma_1 = \\sigma_2 = \\sigma_3 = -p$): $\\mathbf{s} = 0$, so $\\sigma_{\\text{vM}} = 0$! Next, we move from stress at one point to building a finite-element mesh for an entire bending beam.",
      callout: "Uniform external pressure $-p\\mathbf{I}$ slides Mohr's circle horizontally while leaving radius $R$ and von Mises stress $\\sigma_{\\text{vM}}$ strictly invariant.",
      presetPatch: {
        mode: "mohr",
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 65,
        nu: 0.3,
        slenderness: 12
      },
      visibleLayers: ["cauchy", "mohr"],
      focusHandles: [],
      hudIndices: [1, 3, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-4-q4-gauss",
      kicker: "Finite-Element Meshes",
      title: "Discretizing Beams Into Q4 Elements and 2x2 Gauss Points",
      body: "Slides 1 through 3 studied stress at one point in **plane stress** ($\\sigma_{zz} = 0$, for thin sheets). Now we switch to a full loaded cantilever beam in **plane strain** ($\\varepsilon_{zz} = 0$, for thick beams and walls, raising effective stiffness to $E' = E / (1 - \\nu^2)$). The dashed black curve shows the exact analytical **Timoshenko** deflection, combining classical Euler-Bernoulli bending with transverse shear correction $\\kappa = 5/6$.\n\nTo simulate arbitrary shapes on a computer, finite-element software divides the beam into simple 4-node quadrilateral cells called **Q4 elements** and integrates strain energy at `2×2` internal **Gauss sample points** inside each cell.\n\nHere is the geometric snag: a bilinear Q4 element only has straight edges. Forcing straight-edged trapezoids to imitate a smooth curved arc twists their sides awkwardly. Next, we see how two numerical locking failures freeze this standard mesh far stiffer than reality.",
      callout: "Straight-edged Q4 cells sampled at `2×2` Gauss points struggle to curve cleanly without inventing fake internal strain.",
      presetPatch: {
        mode: "locking",
        nu: 0.3,
        slenderness: 16,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      },
      visibleLayers: ["beam", "sweep"],
      focusHandles: [],
      hudIndices: [0, 2, 4],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-5-two-locks",
      kicker: "Locking Pathologies",
      title: "Shear Locking (Slender L/t) vs Volumetric Locking (Near 0.5)",
      body: "Slide 4 split the cantilever into straight-edged `Q4` cells. When a standard full `2×2` Gauss mesh bends, two distinct **purely numerical discretization artifacts** can freeze the red beam far stiffer than real physics.\n\nFirst comes **shear locking**. Even for ordinary steel with **Poisson's ratio** $\\nu = 0.30$ (sideways bulge per axial stretch), making the beam slender (large length-to-thickness ratio $L/t$) forces straight-edged Q4 cells to invent huge fake transverse shear $\\gamma_{xy}$ at off-center sample points.\n\nSecond comes **volumetric locking**. As rubber-like materials approach incompressibility ($\\nu \\to 0.5$), the bulk Lamé parameter $\\lambda = E\\nu / ((1 + \\nu)(1 - 2\\nu))$ shoots toward infinity (gut-check $\\nu = 0.499$: denominator $1 - 2\\nu = 0.002$!). Enforcing zero volume change at all four Gauss points inside each cell exhausts the quad's bending freedom and locks the mesh nearly rigid. Next, we see how selective integration cures both artifacts without making the mesh floppy.",
      callout: "Shear locking strikes slender beams at ordinary $\\nu = 0.30$; volumetric locking strikes near-incompressible materials as $\\nu \\to 0.5$.",
      presetPatch: {
        mode: "locking",
        nu: 0.49,
        slenderness: 32,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      },
      visibleLayers: ["beam", "sweep"],
      focusHandles: [],
      hudIndices: [0, 2, 3],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "intro-6-sri-bbar",
      kicker: "Numerical Cure",
      title: "Hourglass Modes vs Selective Reduced Integration (SRI / B-bar)",
      body: "Slide 5 showed how four Gauss checks per cell over-constrain a `Q4` mesh. Why not evaluate every energy term at just `1` center point instead? Try that naive shortcut and a new numerical artifact appears: **hourglass modes**, unrealistic bowtie zigzags whose strain happens to vanish right at the cell's center, letting the mesh wobble like jelly with zero resistance.\n\nEngineers escape both traps with **Selective Reduced Integration (`SRI` / `B-bar`)**. Split material stiffness into shape-changing deviatoric bending $\\mathbf{D}_{\\text{dev}}$ plus volumetric and shear terms $\\mathbf{D}_{\\text{vol}} + \\mathbf{D}_{\\text{shear}}$.\n\nKeeping full `2×2` Gauss points on $\\mathbf{D}_{\\text{dev}}$ blocks every hourglass bowtie completely, while evaluating $\\mathbf{D}_{\\text{vol}} + \\mathbf{D}_{\\text{shear}}$ at `1` center point lifts both locking traps. Look at the green `SRI` beam tracking exact bending even at $\\nu = 0.495$. Next, you will explore all four experiments yourself.",
      callout: "Green `SRI` lifts both artificial locking traps while `2×2` deviatoric sampling blocks floppy hourglass bowtie modes.",
      presetPatch: {
        mode: "locking",
        nu: 0.495,
        slenderness: 32,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      },
      visibleLayers: ["beam", "sweep", "sriMesh"],
      focusHandles: [],
      hudIndices: [0, 1],
      autoPlay: false,
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  defaultParams: {
    mode: "mohr",
    sigmaXx: 80,
    sigmaYy: 20,
    tauXy: 35,
    hydrostaticP: 0,
    nu: 0.3,
    slenderness: 12
  },
  controls: [
    {
      kind: "segment",
      key: "mode",
      label: "Interactive Mode",
      options: [
        { value: "mohr", label: "Mohr's Circle & Stress" },
        { value: "locking", label: "Q4 Beam Locking" }
      ]
    },
    {
      kind: "slider",
      key: "sigmaXx",
      label: "Normal Stress σ_xx",
      min: -80,
      max: 140,
      step: 5,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "mohr") === "mohr"
    },
    {
      kind: "slider",
      key: "sigmaYy",
      label: "Normal Stress σ_yy",
      min: -80,
      max: 140,
      step: 5,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "mohr") === "mohr"
    },
    {
      kind: "slider",
      key: "tauXy",
      label: "Shear Stress τ_xy",
      min: -80,
      max: 80,
      step: 5,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "mohr") === "mohr"
    },
    {
      kind: "slider",
      key: "hydrostaticP",
      label: "Hydrostatic Pressure p",
      min: 0,
      max: 120,
      step: 5,
      unit: "MPa",
      visibleWhen: (p) => String(p.mode ?? "mohr") === "mohr"
    },
    {
      kind: "slider",
      key: "nu",
      label: "Poisson's Ratio ν",
      min: 0,
      max: 0.499,
      step: 0.001,
      format: (v) => v.toFixed(3),
      visibleWhen: (p) => String(p.mode ?? "mohr") === "locking"
    },
    {
      kind: "slider",
      key: "slenderness",
      label: "Beam Slenderness L/t",
      min: 4,
      max: 40,
      step: 2,
      visibleWhen: (p) => String(p.mode ?? "mohr") === "locking"
    }
  ],
  presets: [
    {
      id: "uniaxial-mohr",
      label: "Biaxial + Shear Mohr",
      description: "Rotate cut-plane θ and watch traction t = σ n trace Mohr's circle at 2θ.",
      params: {
        mode: "mohr",
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0,
        nu: 0.3,
        slenderness: 12
      }
    },
    {
      id: "deep-ocean",
      label: "Deep-Ocean Pressure p=90",
      description: "Adding -p I slides Mohr's circle left by 90 MPa while radius R and von Mises stay invariant.",
      params: {
        mode: "mohr",
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 90,
        nu: 0.3,
        slenderness: 12
      }
    },
    {
      id: "shear-locking",
      label: "Slender Shear Lock (L/t=40)",
      description: "Full 2×2 Q4 locks at ~2% of exact Timoshenko deflection at ν = 0.30 while SRI/B-bar tracks analytical.",
      params: {
        mode: "locking",
        nu: 0.3,
        slenderness: 40,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      }
    },
    {
      id: "volumetric-locking",
      label: "Incompressible Lock (ν=0.499)",
      description: "Plane-strain volumetric constraint traps full Q4; 1-pt volumetric SRI cures locking.",
      params: {
        mode: "locking",
        nu: 0.499,
        slenderness: 30,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      }
    }
  ],
  initSim: (params) => ({
    thetaDeg: 55,
    cachedSlenderness: Number(params.slenderness ?? 12),
    nuSweep: buildNuSweep(Number(params.slenderness ?? 12)),
    lastShowRight: true
  }),
  resetSim: (sim, params) => {
    sim.thetaDeg = 55;
    const s = Number(params.slenderness ?? 12);
    sim.cachedSlenderness = s;
    sim.nuSweep = buildNuSweep(s);
  },
  getHud: (sim, params) => {
    const mode = String(params.mode ?? "mohr");
    if (mode === "locking") {
      const q4 = evalCantilever(params);
      return [
        {
          label: "Full 2×2 Q4",
          value: `${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}%`,
          unit: "exact",
          tone: q4.fullQ4.normalizedDeflection < 0.45 ? "red" : "orange"
        },
        {
          label: "SRI / B-bar Q4",
          value: `${(q4.sriQ4.normalizedDeflection * 100).toFixed(1)}%`,
          unit: "exact",
          tone: "green"
        },
        {
          label: "Locking Stiffness",
          value: `${q4.lockingStiffnessRatio.toFixed(1)}x`,
          tone: q4.lockingStiffnessRatio > 3 ? "red" : "blue"
        },
        {
          label: "Poisson ν",
          value: Number(params.nu ?? 0.3).toFixed(3),
          tone: Number(params.nu ?? 0.3) > 0.48 ? "purple" : "ink"
        },
        {
          label: "Slenderness L/t",
          value: Number(params.slenderness ?? 12).toFixed(0),
          tone: "ink"
        }
      ];
    }

    const m = evalMohr(sim, params);
    return [
      { label: "Cut Angle θ", value: sim.thetaDeg.toFixed(1), unit: "°", tone: "purple" },
      { label: "Normal σ_n", value: m.sigmaN.toFixed(1), unit: "MPa", tone: "blue" },
      { label: "Shear τ_n", value: m.tauN.toFixed(1), unit: "MPa", tone: "orange" },
      { label: "Principals σ₁,σ₂", value: `${m.sigma1.toFixed(0)}, ${m.sigma2.toFixed(0)}`, unit: "MPa", tone: "ink" },
      { label: "von Mises", value: m.vonMises.toFixed(1), unit: "MPa", tone: "green" }
    ];
  },
  getHandles: (safe, state) => {
    const mode = String(state.params.mode ?? "mohr");

    if (mode === "locking") {
      const showSweep = hasLayer(state, "sweep");
      state.sim.lastShowRight = showSweep;
      const g = getMohrGeometry(safe, showSweep);
      const slenderness = Number(state.params.slenderness ?? 12);
      const nu = Number(state.params.nu ?? 0.3);
      const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
      const leftInner = {
        x: g.left.x + 12,
        y: g.left.y + lHeaderH,
        w: Math.max(40, g.left.w - 24),
        h: Math.max(40, g.left.h - lHeaderH - 12)
      };
      const beamX0 = leftInner.x + 24;
      const beamMaxW = Math.max(60, leftInner.w - 48);
      const beamLenPx = beamMaxW * clamp((slenderness - 4) / 36, 0.12, 1.0);
      const beamCy = leftInner.y + leftInner.h * 0.34;

      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12)
      };
      const px0 = rightInner.x + 42;
      const pw = Math.max(50, rightInner.w - 58);
      const py0 = rightInner.y + 18;
      const ph = Math.max(40, rightInner.h - 42);
      const nuX = px0 + clamp(nu / 0.499, 0, 1) * pw;
      const q4 = evalCantilever(state.params);
      const nuY = py0 + ph * (1 - clamp(q4.fullQ4.normalizedDeflection, 0, 1.15) / 1.2);

      const allHandles: DragHandle[] = [
        {
          id: "beam_slenderness",
          x: beamX0 + beamLenPx,
          y: beamCy,
          radius: 8.5,
          label: `L/t = ${slenderness.toFixed(0)}`
        }
      ];
      if (showSweep) {
        allHandles.push({
          id: "nu_slider",
          x: nuX,
          y: nuY,
          radius: 8.5,
          label: `ν = ${nu.toFixed(3)}`
        });
      }
      return allHandles.filter((hd) => isHandleFocused(state, hd.id));
    }

    // Mohr's Circle handles
    const showMohr = hasLayer(state, "mohr");
    state.sim.lastShowRight = showMohr;
    const g = getMohrGeometry(safe, showMohr);
    const mohr = evalMohr(state.sim, state.params);
    const mohrBase = computeMohrCircle({
      sigmaXx: Number(state.params.sigmaXx ?? 80),
      sigmaYy: Number(state.params.sigmaYy ?? 20),
      tauXy: Number(state.params.tauXy ?? 35),
      thetaDeg: state.sim.thetaDeg,
      hydrostaticP: 0
    });

    const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
    const leftInner = {
      x: g.left.x + 12,
      y: g.left.y + lHeaderH,
      w: Math.max(40, g.left.w - 24),
      h: Math.max(40, g.left.h - lHeaderH - 12)
    };
    const bCx = leftInner.x + leftInner.w * 0.5;
    const bCy = leftInner.y + leftInner.h * 0.56;
    const orbitR = clamp(Math.min(leftInner.w, leftInner.h - 24) * 0.32, 34, 88);
    const thetaRad = (state.sim.thetaDeg * Math.PI) / 180;

    const allHandles: DragHandle[] = [
      {
        id: "cut_angle",
        x: clamp(bCx + Math.cos(thetaRad) * orbitR, leftInner.x + 14, leftInner.x + leftInner.w - 14),
        y: clamp(bCy - Math.sin(thetaRad) * orbitR, leftInner.y + 18, leftInner.y + leftInner.h - 14),
        radius: 8.5,
        label: `θ=${state.sim.thetaDeg.toFixed(0)}°`
      }
    ];

    if (showMohr) {
      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12),
        cx: g.right.x + g.right.w * 0.5,
        cy: g.right.y + rHeaderH + (g.right.h - rHeaderH - 12) * 0.5,
        fullW: g.right.w,
        fullH: g.right.h
      };
      const tr = getMohrCircleTransform(rightInner, mohr, mohrBase);
      const ptX = tr.ox + mohr.sigmaN * tr.scale;
      const ptY = tr.oy + mohr.tauN * tr.scale;
      const ctrX = clamp(tr.ox + mohr.center * tr.scale, rightInner.x + 18, rightInner.x + rightInner.w - 18);

      allHandles.push(
        {
          id: "mohr_point",
          x: clamp(ptX, rightInner.x + 16, rightInner.x + rightInner.w - 16),
          y: clamp(ptY, rightInner.y + 16, rightInner.y + rightInner.h - 16),
          radius: 8.5,
          label: `2θ (${mohr.sigmaN.toFixed(0)}, ${mohr.tauN.toFixed(0)})`
        },
        {
          id: "mohr_center",
          x: ctrX,
          y: tr.oy,
          radius: 7.5,
          label: `p=${Number(state.params.hydrostaticP ?? 0).toFixed(0)} MPa`
        }
      );
    }

    return allHandles.filter((hd) => isHandleFocused(state, hd.id));
  },
  onDrag: (handleId, ctx, sim) => {
    const mode = String(ctx.params.mode ?? "mohr");
    const g = getMohrGeometry(ctx.safe, sim.lastShowRight);

    if (mode === "locking") {
      if (handleId === "beam_slenderness") {
        const leftInnerX = g.left.x + 12;
        const leftInnerW = Math.max(40, g.left.w - 24);
        const beamX0 = leftInnerX + 24;
        const beamMaxW = Math.max(60, leftInnerW - 48);
        const frac = clamp((ctx.x - beamX0) / beamMaxW, 0, 1);
        const newSlend = Math.round((4 + frac * 36) / 2) * 2;
        ctx.params.slenderness = clamp(newSlend, 4, 40);
        sim.cachedSlenderness = Number(ctx.params.slenderness);
        sim.nuSweep = buildNuSweep(sim.cachedSlenderness);
      } else if (handleId === "nu_slider") {
        const rightInnerX = g.right.x + 12;
        const rightInnerW = Math.max(40, g.right.w - 24);
        const px0 = rightInnerX + 42;
        const pw = Math.max(50, rightInnerW - 58);
        const frac = clamp((ctx.x - px0) / pw, 0, 1);
        const newNu = Math.round(frac * 0.499 * 1000) / 1000;
        ctx.params.nu = clamp(newNu, 0, 0.499);
      }
      return;
    }

    if (handleId === "cut_angle") {
      const lHeaderH = g.left.h < 148 ? 22 : g.left.w < 460 ? 32 : 34;
      const leftInner = {
        x: g.left.x + 12,
        y: g.left.y + lHeaderH,
        w: Math.max(40, g.left.w - 24),
        h: Math.max(40, g.left.h - lHeaderH - 12)
      };
      const bCx = leftInner.x + leftInner.w * 0.5;
      const bCy = leftInner.y + leftInner.h * 0.56;
      const ang = (Math.atan2(bCy - ctx.y, ctx.x - bCx) * 180) / Math.PI;
      sim.thetaDeg = ang;
    } else if (handleId === "mohr_point") {
      const mohr = evalMohr(sim, ctx.params);
      const mohrBase = computeMohrCircle({
        sigmaXx: Number(ctx.params.sigmaXx ?? 80),
        sigmaYy: Number(ctx.params.sigmaYy ?? 20),
        tauXy: Number(ctx.params.tauXy ?? 35),
        thetaDeg: sim.thetaDeg,
        hydrostaticP: 0
      });
      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12),
        cx: g.right.x + g.right.w * 0.5,
        cy: g.right.y + rHeaderH + (g.right.h - rHeaderH - 12) * 0.5,
        fullW: g.right.w,
        fullH: g.right.h
      };
      const tr = getMohrCircleTransform(rightInner, mohr, mohrBase);
      const sigRel = (ctx.x - tr.ox) / tr.scale - mohr.center;
      const tauRel = (ctx.y - tr.oy) / tr.scale;
      // On (+sigma, +tau down), CCW angle on circle = atan2(-tauN, sigN - C) = 2*(theta - theta_p)
      const phi = Math.atan2(-tauRel, sigRel);
      const thetaRad = 0.5 * phi + (mohr.thetaPrincipalDeg * Math.PI) / 180;
      sim.thetaDeg = (thetaRad * 180) / Math.PI;
    } else if (handleId === "mohr_center") {
      const mohr = evalMohr(sim, ctx.params);
      const mohrBase = computeMohrCircle({
        sigmaXx: Number(ctx.params.sigmaXx ?? 80),
        sigmaYy: Number(ctx.params.sigmaYy ?? 20),
        tauXy: Number(ctx.params.tauXy ?? 35),
        thetaDeg: sim.thetaDeg,
        hydrostaticP: 0
      });
      const rHeaderH = g.right.h < 148 ? 22 : g.right.w < 460 ? 32 : 34;
      const rightInner = {
        x: g.right.x + 12,
        y: g.right.y + rHeaderH,
        w: Math.max(40, g.right.w - 24),
        h: Math.max(40, g.right.h - rHeaderH - 12),
        cx: g.right.x + g.right.w * 0.5,
        cy: g.right.y + rHeaderH + (g.right.h - rHeaderH - 12) * 0.5,
        fullW: g.right.w,
        fullH: g.right.h
      };
      const tr = getMohrCircleTransform(rightInner, mohr, mohrBase);
      const targetC = (ctx.x - tr.ox) / tr.scale;
      const pNew = Math.round((mohrBase.center - targetC) / 5) * 5;
      ctx.params.hydrostaticP = clamp(pNew, 0, 120);
    }
  },
  draw: (ctx, safe, state) => {
    const mode = String(state.params.mode ?? "mohr");

    if (mode === "locking") {
      const showSweep = hasLayer(state, "sweep");
      const showSri = hasLayer(state, "sriMesh");
      state.sim.lastShowRight = showSweep;
      const g = getMohrGeometry(safe, showSweep);
      const slenderness = Number(state.params.slenderness ?? 12);
      if (state.sim.cachedSlenderness !== slenderness) {
        state.sim.cachedSlenderness = slenderness;
        state.sim.nuSweep = buildNuSweep(slenderness);
      }

      const q4 = evalCantilever(state.params);
      const nu = Number(state.params.nu ?? 0.3);

      // Left Panel: 4×2 Q4 Cantilever Mesh Comparison
      const leftInner = drawPanelFrame(
        ctx,
        g.left.x,
        g.left.y,
        g.left.w,
        g.left.h,
        "2D Q4 Cantilever Beam (4×2 Mesh)",
        `L/t = ${slenderness.toFixed(0)} · ν = ${nu.toFixed(3)}`,
        PALETTE.blue
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
      ctx.clip();

      const beamX0 = leftInner.x + 24;
      const beamMaxW = Math.max(60, leftInner.w - 48);
      const beamLenPx = beamMaxW * clamp((slenderness - 4) / 36, 0.12, 1.0);
      const beamThickPx = clamp(beamLenPx / Math.min(slenderness, 18), 14, 40);
      const beamCy = leftInner.y + leftInner.h * 0.34;

      // Scale displacement visually so SRI tip sits cleanly inside panel
      const maxVisualDrop = Math.max(32, leftInner.h * 0.42);
      const dispScale =
        q4.analyticalTipDeflection > 1e-12
          ? maxVisualDrop / Math.max(q4.analyticalTipDeflection, q4.sriQ4.tipDeflection)
          : 1;

      const mapNode = (pt: [number, number]): [number, number] => [
        beamX0 + (pt[0] / slenderness) * beamLenPx,
        beamCy - (pt[1] * beamThickPx + (pt[1] !== 0 ? 0 : 0)) - 0
      ];
      // Map deformed coordinates: X scaled to beamLenPx, Y thickness + amplified deflection
      const mapDefNode = (
        refPt: [number, number],
        defPt: [number, number]
      ): [number, number] => {
        const ux = defPt[0] - refPt[0];
        const uy = defPt[1] - refPt[1];
        return [
          beamX0 + (refPt[0] / slenderness) * beamLenPx + ux * dispScale * 0.25,
          beamCy - refPt[1] * beamThickPx - uy * dispScale
        ];
      };

      // Fixed wall hatching at x = 0
      ctx.strokeStyle = PALETTE.slate;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(beamX0, beamCy - beamThickPx * 0.85);
      ctx.lineTo(beamX0, beamCy + beamThickPx * 0.85);
      ctx.stroke();

      // Reference outline
      ctx.save();
      ctx.strokeStyle = PALETTE.mute;
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.strokeRect(
        beamX0,
        beamCy - beamThickPx * 0.5,
        beamLenPx,
        beamThickPx
      );
      ctx.restore();

      const drawMesh = (
        nodes: [number, number][],
        strokeCol: string,
        fillCol: string,
        lw: number
      ) => {
        ctx.save();
        ctx.fillStyle = fillCol;
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = lw;
        for (const [n0, n1, n2, n3] of q4.elements) {
          const p0 = mapDefNode(q4.refNodes[n0], nodes[n0]);
          const p1 = mapDefNode(q4.refNodes[n1], nodes[n1]);
          const p2 = mapDefNode(q4.refNodes[n2], nodes[n2]);
          const p3 = mapDefNode(q4.refNodes[n3], nodes[n3]);
          ctx.beginPath();
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
          ctx.lineTo(p2[0], p2[1]);
          ctx.lineTo(p3[0], p3[1]);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        ctx.restore();
      };

      // Draw SRI mesh (tracking analytical) and Full 2x2 mesh (locked)
      if (showSri) {
        drawMesh(
          q4.sriQ4.deformedNodes,
          PALETTE.green,
          "rgba(27, 175, 122, 0.16)",
          1.6
        );
      }
      drawMesh(
        q4.fullQ4.deformedNodes,
        PALETTE.red,
        "rgba(227, 73, 72, 0.2)",
        1.8
      );

      // Analytical Timoshenko centerline dashed curve
      ctx.save();
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      const Ep = 10000 / (1 - nu * nu);
      const I = 1 / 12;
      const G = 10000 / (2 * (1 + nu));
      const kappa = 5 / 6;
      for (let i = 0; i <= 24; i++) {
        const x = (i / 24) * slenderness;
        const vBend = (1.0 * x * x * (3 * slenderness - x)) / (6 * Ep * I);
        const vShear = (1.0 * x) / (kappa * G * 1.0);
        const vTot = vBend + vShear;
        const sx = beamX0 + (x / slenderness) * beamLenPx;
        const sy = beamCy + vTot * dispScale;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.restore();

      // Tip load arrow P
      drawArrow(
        ctx,
        beamX0 + beamLenPx,
        beamCy - beamThickPx * 0.5 - 26,
        beamX0 + beamLenPx,
        beamCy - beamThickPx * 0.5 - 2,
        { color: PALETTE.orange, lineWidth: 2 }
      );
      drawPillLabel(ctx, "Tip Load P", beamX0 + beamLenPx - 4, beamCy - beamThickPx * 0.5 - 30, {
        align: "right",
        color: PALETTE.orange,
        border: PALETTE.orange + "66",
        bounds: leftInner
      });

      // Legend badges at bottom of left panel
      drawPillLabel(
        ctx,
        `Full 2×2: ${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}% (LOCKED)`,
        leftInner.x + 8,
        leftInner.y + leftInner.h - (showSri ? 29 : 10),
        { align: "left", color: PALETTE.red, border: PALETTE.red, bounds: leftInner }
      );
      if (showSri) {
        drawPillLabel(
          ctx,
          `SRI / B-bar: ${(q4.sriQ4.normalizedDeflection * 100).toFixed(1)}% · Dashed = Timoshenko`,
          leftInner.x + 8,
          leftInner.y + leftInner.h - 10,
          { align: "left", color: PALETTE.green, border: PALETTE.green, bounds: leftInner }
        );
      } else {
        drawPillLabel(
          ctx,
          "Dashed = Exact Timoshenko",
          leftInner.x + leftInner.w - 8,
          leftInner.y + leftInner.h - 10,
          { align: "right", color: PALETTE.ink, border: PALETTE.line, bounds: leftInner }
        );
      }
      ctx.restore();

      // Right Panel: Normalized Deflection vs Poisson's ratio ν
      if (showSweep) {
        const rightInner = drawPanelFrame(
          ctx,
          g.right.x,
          g.right.y,
          g.right.w,
          g.right.h,
          "Locking Sweep: δ_FEM / δ_Timoshenko vs ν",
          `Lock factor ${q4.lockingStiffnessRatio.toFixed(1)}x`,
          PALETTE.red
        );

        ctx.save();
        ctx.beginPath();
        ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
        ctx.clip();

        const px0 = rightInner.x + 42;
        const pw = Math.max(50, rightInner.w - 58);
        const py0 = rightInner.y + 18;
        const ph = Math.max(40, rightInner.h - 42);

        // Axes & grid
        ctx.strokeStyle = PALETTE.line;
        ctx.lineWidth = 1;
        for (const frac of [0, 0.25, 0.5, 0.75, 1.0]) {
          const yVal = frac * 1.2;
          const py = py0 + ph * (1 - yVal / 1.2);
          ctx.beginPath();
          ctx.moveTo(px0, py);
          ctx.lineTo(px0 + pw, py);
          ctx.stroke();
        }
        ctx.strokeStyle = PALETTE.slate;
        ctx.beginPath();
        ctx.moveTo(px0, py0);
        ctx.lineTo(px0, py0 + ph);
        ctx.lineTo(px0 + pw, py0 + ph);
        ctx.stroke();

        // Analytical 1.0 reference line
        const yExact = py0 + ph * (1 - 1.0 / 1.2);
        ctx.save();
        ctx.strokeStyle = PALETTE.ink;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(px0, yExact);
        ctx.lineTo(px0 + pw, yExact);
        ctx.stroke();
        ctx.restore();

        const plotCurve = (
          getter: (pt: { nu: number; fullNorm: number; sriNorm: number }) => number,
          color: string
        ) => {
          ctx.beginPath();
          state.sim.nuSweep.forEach((pt, idx) => {
            const x = px0 + (pt.nu / 0.499) * pw;
            const y = py0 + ph * (1 - clamp(getter(pt), 0, 1.2) / 1.2);
            if (idx === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = 2.4;
          ctx.stroke();
        };

        if (showSri) {
          plotCurve((pt) => pt.sriNorm, PALETTE.green);
        }
        plotCurve((pt) => pt.fullNorm, PALETTE.red);

        // Current ν vertical marker
        const curX = px0 + clamp(nu / 0.499, 0, 1) * pw;
        drawDashedLeader(ctx, curX, py0, curX, py0 + ph, PALETTE.purple);

        ctx.font = '600 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.sub;
        ctx.textAlign = "left";
        ctx.fillText("δ_FEM / δ_exact", px0 + 4, py0 + 8);
        ctx.textAlign = "right";
        ctx.fillText("1.0", px0 - 5, yExact + 3);
        ctx.fillText("0.0", px0 - 5, py0 + ph + 2);
        ctx.textAlign = "center";
        ctx.fillText("ν = 0.0", px0 + 18, py0 + ph + 14);
        ctx.fillText("ν = 0.3", px0 + (0.3 / 0.499) * pw, py0 + ph + 14);
        ctx.fillText("0.499", px0 + pw - 8, py0 + ph + 14);

        if (showSri) {
          drawBadge(ctx, "SRI / B-bar", px0 + pw - 44, yExact - 14, PALETTE.green, {
            bounds: rightInner
          });
        }
        drawBadge(ctx, "Full 2×2 Q4", px0 + 52, py0 + ph - 18, PALETTE.red, {
          bounds: rightInner
        });

        ctx.restore();
      }

      const handles = lab34MohrLocking.getHandles!(safe, state);
      for (const hd of handles) {
        drawDragHandle(ctx, hd, {
          hovered: state.hoveredHandle === hd.id,
          active: state.activeHandle === hd.id,
          accent: hd.id === "beam_slenderness" ? PALETTE.blue : PALETTE.purple,
          bounds: hd.id === "beam_slenderness" ? leftInner : g.right
        });
      }
      return;
    }

    // Stress Block & Mohr's Circle
    const showMohr = hasLayer(state, "mohr");
    state.sim.lastShowRight = showMohr;
    const g = getMohrGeometry(safe, showMohr);
    const mohr = evalMohr(state.sim, state.params);
    const p = Number(state.params.hydrostaticP ?? 0);
    const mohrBase = computeMohrCircle({
      sigmaXx: Number(state.params.sigmaXx ?? 80),
      sigmaYy: Number(state.params.sigmaYy ?? 20),
      tauXy: Number(state.params.tauXy ?? 35),
      thetaDeg: state.sim.thetaDeg,
      hydrostaticP: 0
    });

    const leftInner = drawPanelFrame(
      ctx,
      g.left.x,
      g.left.y,
      g.left.w,
      g.left.h,
      "2D Cauchy Stress Element & Cut Plane",
      `t = σ n = (${mohr.traction[0].toFixed(1)}, ${mohr.traction[1].toFixed(1)}) MPa`,
      PALETTE.blue
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(leftInner.x, leftInner.y, leftInner.w, leftInner.h);
    ctx.clip();

    const legendRows = leftInner.w < 340 ? 2 : 1;
    const legendReserve = legendRows * 19 + 4;
    const bCx = leftInner.x + leftInner.w * 0.5;
    const bCy = leftInner.y + legendReserve + (leftInner.h - legendReserve) * 0.48;
    const halfBox = clamp(Math.min(leftInner.w, leftInner.h - legendReserve) * 0.19, 24, 54);
    const orbitR = clamp(Math.min(leftInner.w, leftInner.h - legendReserve) * 0.32, 34, 88);

    // Orbit ring for cut-plane angle
    ctx.beginPath();
    ctx.arc(bCx, bCy, orbitR, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(98, 80, 214, 0.22)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.setLineDash([]);

    // Material square element
    drawRoundedBox(
      ctx,
      bCx - halfBox,
      bCy - halfBox,
      halfBox * 2,
      halfBox * 2,
      4,
      {
        fill: p > 0 ? "rgba(98, 80, 214, 0.08)" : "rgba(42, 120, 214, 0.08)",
        stroke: PALETTE.slate,
        lineWidth: 1.8
      }
    );

    // Cut plane passing through element center perpendicular to n(theta)
    const thetaRad = (state.sim.thetaDeg * Math.PI) / 180;
    const nx = Math.cos(thetaRad);
    const ny = Math.sin(thetaRad); // math +y up; screen y is -ny
    const mx = -ny;
    const my = nx;

    const cutSpan = halfBox * 1.48;
    ctx.strokeStyle = PALETTE.purple;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(bCx - mx * cutSpan, bCy + my * cutSpan);
    ctx.lineTo(bCx + mx * cutSpan, bCy - my * cutSpan);
    ctx.stroke();

    // Principal stress axis dashed
    const tpRad = (mohr.thetaPrincipalDeg * Math.PI) / 180;
    ctx.save();
    ctx.strokeStyle = PALETTE.mute;
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(
      bCx - Math.cos(tpRad) * halfBox * 1.25,
      bCy + Math.sin(tpRad) * halfBox * 1.25
    );
    ctx.lineTo(
      bCx + Math.cos(tpRad) * halfBox * 1.25,
      bCy - Math.sin(tpRad) * halfBox * 1.25
    );
    ctx.stroke();
    ctx.restore();

    // Unit normal n(theta)
    drawArrow(ctx, bCx, bCy, bCx + nx * 36, bCy - ny * 36, {
      color: PALETTE.slate,
      lineWidth: 1.6,
      headLen: 7
    });

    // Traction vector t = sigma_n * n + tau_n * m
    const vecScale = clamp(orbitR / Math.max(80, Math.hypot(mohr.traction[0], mohr.traction[1])), 0.28, 0.8);
    const snEndX = bCx + mohr.sigmaN * nx * vecScale;
    const snEndY = bCy - mohr.sigmaN * ny * vecScale;
    const tEndX = bCx + mohr.traction[0] * vecScale;
    const tEndY = bCy - mohr.traction[1] * vecScale;

    if (Math.abs(mohr.sigmaN) > 1) {
      drawArrow(ctx, bCx, bCy, snEndX, snEndY, {
        color: PALETTE.blue,
        lineWidth: 2.2
      });
    }
    if (Math.abs(mohr.tauN) > 1) {
      drawArrow(ctx, snEndX, snEndY, tEndX, tEndY, {
        color: PALETTE.orange,
        lineWidth: 2.2
      });
    }
    drawArrow(ctx, bCx, bCy, tEndX, tEndY, {
      color: PALETTE.green,
      lineWidth: 2.4
    });

    // Hydrostatic pressure inward arrows when p > 0
    if (p > 5) {
      const pLen = clamp(p * 0.2, 8, 22);
      drawArrow(ctx, bCx - halfBox - pLen - 6, bCy, bCx - halfBox - 3, bCy, {
        color: PALETTE.purple,
        lineWidth: 1.6,
        headLen: 6
      });
      drawArrow(ctx, bCx + halfBox + pLen + 6, bCy, bCx + halfBox + 3, bCy, {
        color: PALETTE.purple,
        lineWidth: 1.6,
        headLen: 6
      });
      drawArrow(ctx, bCx, bCy - halfBox - pLen - 6, bCx, bCy - halfBox - 3, {
        color: PALETTE.purple,
        lineWidth: 1.6,
        headLen: 6
      });
      drawArrow(ctx, bCx, bCy + halfBox + pLen + 6, bCx, bCy + halfBox + 3, {
        color: PALETTE.purple,
        lineWidth: 1.6,
        headLen: 6
      });
    }

    drawPillRow(
      ctx,
      [
        { text: "Blue: σ_n", color: PALETTE.blue, border: PALETTE.blue },
        { text: "Orange: τ_n", color: PALETTE.orange, border: PALETTE.orange },
        { text: "Green: t", color: PALETTE.green, border: PALETTE.green },
        { text: "Dashed: θ_p", color: PALETTE.sub, border: PALETTE.line }
      ],
      leftInner.x + 6,
      leftInner.y + 10,
      leftInner.w - 12,
      { align: "center", rowH: 18 }
    );

    drawPillLabel(
      ctx,
      `σ_n=${mohr.sigmaN.toFixed(1)} · τ_n=${mohr.tauN.toFixed(1)} MPa · θ_p=${mohr.thetaPrincipalDeg.toFixed(1)}°`,
      leftInner.cx,
      leftInner.y + leftInner.h - 11,
      { color: PALETTE.ink, border: PALETTE.line, bounds: leftInner }
    );
    ctx.restore();

    // Right Panel: Mohr's Circle
    if (showMohr) {
      const rightInner = drawPanelFrame(
        ctx,
        g.right.x,
        g.right.y,
        g.right.w,
        g.right.h,
        "Mohr's Circle (2θ Synchronization)",
        `C=${mohr.center.toFixed(1)} · R=${mohr.radius.toFixed(1)} MPa`,
        PALETTE.purple
      );

      ctx.save();
      ctx.beginPath();
      ctx.rect(rightInner.x, rightInner.y, rightInner.w, rightInner.h);
      ctx.clip();

      const tr = getMohrCircleTransform(rightInner, mohr, mohrBase);
      // Axes (+σ right, +τ down so physical CCW θ -> CCW 2θ)
      ctx.strokeStyle = PALETTE.line;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(rightInner.x + 8, tr.oy);
      ctx.lineTo(rightInner.x + rightInner.w - 8, tr.oy);
      ctx.moveTo(tr.ox, rightInner.y + 8);
      ctx.lineTo(tr.ox, rightInner.y + rightInner.h - 8);
      ctx.stroke();

      // Axis captions
      ctx.font = '600 9.5px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      ctx.textAlign = "right";
      ctx.fillText("+σ_n", rightInner.x + rightInner.w - 8, tr.oy - 8);
      ctx.fillText("-τ_n (up)", tr.ox - 6, rightInner.y + 14);
      ctx.fillText("+τ_n (down)", tr.ox - 6, rightInner.y + rightInner.h - 8);

      // Compact MPa ticks on σ and τ axes
      ctx.font = '500 8px ui-monospace, monospace';
      ctx.fillStyle = PALETTE.sub;
      const sigmaTick = 200 * tr.scale >= 28 ? 200 : 100;
      for (const sgn of [-1, 1]) {
        const val = sgn * sigmaTick;
        const tx = tr.ox + val * tr.scale;
        if (tx >= rightInner.x + 20 && tx <= rightInner.x + rightInner.w - 22 && Math.abs(tx - tr.ox) >= 28) {
          ctx.beginPath();
          ctx.moveTo(tx, tr.oy - 3);
          ctx.lineTo(tx, tr.oy + 3);
          ctx.stroke();
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(`${val}`, tx, tr.oy + 4);
        }
      }
      const tauTick = 100 * tr.scale >= 18 ? 100 : 50;
      for (const sgn of [-1, 1]) {
        const val = sgn * tauTick;
        const ty = tr.oy + val * tr.scale;
        if (ty >= rightInner.y + 22 && ty <= rightInner.y + rightInner.h - 22 && Math.abs(ty - tr.oy) >= 18) {
          ctx.beginPath();
          ctx.moveTo(tr.ox - 3, ty);
          ctx.lineTo(tr.ox + 3, ty);
          ctx.stroke();
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(`${val > 0 ? "+" : ""}${val}`, tr.ox + 5, ty);
        }
      }
      ctx.textBaseline = "alphabetic";

      // Ghost baseline circle (p = 0) if hydrostatic pressure > 0
      if (p > 0.5) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(
          tr.ox + mohrBase.center * tr.scale,
          tr.oy,
          Math.max(2, mohrBase.radius * tr.scale),
          0,
          Math.PI * 2
        );
        ctx.strokeStyle = PALETTE.mute;
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      }

      // Main Mohr's circle
      const cScreenX = tr.ox + mohr.center * tr.scale;
      const rScreen = Math.max(2, mohr.radius * tr.scale);
      ctx.beginPath();
      ctx.arc(cScreenX, tr.oy, rScreen, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(42, 120, 214, 0.07)";
      ctx.fill();
      ctx.strokeStyle = PALETTE.blue;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      // Reference diameter (theta = 0 state X to theta = 90 state Y)
      const x0Pt = [
        tr.ox + mohr.sigmaXxEff * tr.scale,
        tr.oy + mohr.tauXyEff * tr.scale
      ];
      const y0Pt = [
        tr.ox + mohr.sigmaYyEff * tr.scale,
        tr.oy - mohr.tauXyEff * tr.scale
      ];
      ctx.save();
      ctx.strokeStyle = PALETTE.mute;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(x0Pt[0], x0Pt[1]);
      ctx.lineTo(y0Pt[0], y0Pt[1]);
      ctx.stroke();
      ctx.restore();

      // Active cut-plane diameter (theta to theta + 90)
      const pCutX = tr.ox + mohr.sigmaN * tr.scale;
      const pCutY = tr.oy + mohr.tauN * tr.scale;
      const pOppX = cScreenX - (pCutX - cScreenX);
      const pOppY = tr.oy - (pCutY - tr.oy);
      ctx.strokeStyle = PALETTE.purple;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(pOppX, pOppY);
      ctx.lineTo(pCutX, pCutY);
      ctx.stroke();

      // Principal stress dots (σ₁, 0) and (σ₂, 0), kept clear of circumference overlap on small screens
      const s1X = tr.ox + mohr.sigma1 * tr.scale;
      const s2X = tr.ox + mohr.sigma2 * tr.scale;
      const closePrincipals = Math.abs(s1X - s2X) < 58;
      for (const [idx, [px, lbl]] of (
        [
          [s1X, `σ₁=${mohr.sigma1.toFixed(0)}`],
          [s2X, `σ₂=${mohr.sigma2.toFixed(0)}`]
        ] as const
      ).entries()) {
        ctx.beginPath();
        ctx.arc(px, tr.oy, 4, 0, Math.PI * 2);
        ctx.fillStyle = PALETTE.green;
        ctx.fill();
        const labelX = clamp(px + (closePrincipals ? (idx === 0 ? 18 : -18) : 0), rightInner.x + 26, rightInner.x + rightInner.w - 26);
        const labelY = idx === 0 ? tr.oy + 16 : tr.oy - 10;
        ctx.font = '600 9.5px ui-monospace, monospace';
        ctx.fillStyle = PALETTE.green;
        ctx.textAlign = "center";
        ctx.fillText(lbl, labelX, labelY);
      }

      drawPillLabel(
        ctx,
        `von Mises = ${mohr.vonMises.toFixed(1)} MPa`,
        rightInner.x + rightInner.w - 8,
        rightInner.y + 13,
        { align: "right", color: PALETTE.green, border: PALETTE.green, bounds: rightInner }
      );

      ctx.restore();
    }

    const handles = lab34MohrLocking.getHandles!(safe, state);
    for (const hd of handles) {
      drawDragHandle(ctx, hd, {
        hovered: state.hoveredHandle === hd.id,
        active: state.activeHandle === hd.id,
        accent: hd.id === "mohr_center" ? PALETTE.blue : PALETTE.purple,
        labelOffsetY: hd.id === "mohr_center" ? 22 : -22,
        bounds: hd.id === "cut_angle" ? leftInner : g.right
      });
    }
  },
  Inspector: Lab34Inspector,
  steps: [
    {
      id: "mohr-2theta",
      title: "Cut-Plane Rotation & 2-Theta Synchronization",
      body: "On screen right now, a biaxially loaded steel square ($\\sigma_{xx} = 75\\text{ MPa}$, $\\sigma_{yy} = 15\\text{ MPa}$, $\\tau_{xy} = 35\\text{ MPa}$) is sliced by the purple cut plane at $\\theta = 55^\\circ$. Green Cauchy traction $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ splits into blue normal pull $\\sigma_n$ and large orange sliding shear $\\tau_n$.\n\nA student sees the strong applied shear $\\tau_{xy} = 35\\text{ MPa}$ on the block's outer faces and claims that every internal cut plane inside this plate must carry nonzero sliding shear.\n\nFalsify that claim by locating an internal slice orientation where sliding shear traction vanishes ($|\\tau_n| \\le 3\\text{ MPa}$).",
      tryPrompt:
        "Falsify the always-nonzero-shear claim by finding an internal slice orientation where tangential shear traction drops to near zero ($|\\tau_n| \\le 3\\text{ MPa}$).",
      presetPatch: {
        mode: "mohr",
        sigmaXx: 75,
        sigmaYy: 15,
        tauXy: 35,
        hydrostaticP: 0,
        nu: 0.3,
        slenderness: 12
      },
      visibleControls: ["tauXy", "sigmaXx", "sigmaYy"],
      visibleLayers: ["cauchy"],
      focusHandles: ["cut_angle"],
      hudIndices: [0, 1, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Locate a principal plane orientation where sliding shear traction vanishes ($|\\tau_n| \\le 3\\text{ MPa}$).",
        hint: "In $\\tau_n(\\theta) = -\\frac{\\sigma_{xx}-\\sigma_{yy}}{2}\\sin 2\\theta + \\tau_{xy}\\cos 2\\theta$, what orientation angle $\\theta_p$ makes the shear component vanish identically?",
        check: (sim, params) => Math.abs(evalMohr(sim, params).tauN) <= 3.0,
        progressText: (sim, params) => {
          const m = evalMohr(sim, params);
          return `θ = ${sim.thetaDeg.toFixed(1)}° (2θ = ${(2 * sim.thetaDeg).toFixed(0)}°) · |τ_n| = ${Math.abs(m.tauN).toFixed(1)} MPa`;
        },
        insight:
          "Because Cauchy traction transforms with $\\cos(2\\theta)$ and $\\sin(2\\theta)$, rotating the cut by `90°` sweeps `180°` across Mohr's circle."
      },
      takeaway:
        "Rotating a physical cut plane by $\\theta$ rotates its traction coordinates by $2\\theta$ onto principal planes where shear vanishes.",
      whyExplanation:
        "You just refuted the claim by diagonalizing a 2D symmetric Cauchy stress tensor geometrically. Solving $\\tan 2\\theta_p = 2\\tau_{xy}/(\\sigma_{xx} - \\sigma_{yy})$ always uncovers two perpendicular principal planes (`90°` apart physically, `180°` apart on Mohr's circle) where sliding shear vanishes and normal stress attains its coordinate-independent extrema $(\\sigma_1, \\sigma_2)$. Brittle cracks open perpendicular to $\\sigma_1$, while ductile shear slip peaks `45°` away from $\\theta_p$. Next, we open Mohr's circle on the right and test whether uniform water pressure changes yield risk.",
      camera: { scale: 1.16, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Cauchy Traction & 2-Theta Mohr Circle",
        formula:
          "\\sigma_n(\\theta) = \\frac{\\sigma_{xx}+\\sigma_{yy}}{2} + \\frac{\\sigma_{xx}-\\sigma_{yy}}{2}\\cos 2\\theta + \\tau_{xy}\\sin 2\\theta, \\qquad \\tau_n(\\theta) = -\\frac{\\sigma_{xx}-\\sigma_{yy}}{2}\\sin 2\\theta + \\tau_{xy}\\cos 2\\theta",
        note: "Traction $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ maps onto a circle of center $C = \\frac{1}{2}(\\sigma_{xx}+\\sigma_{yy})$ and radius $R$ parameterized by $2\\theta$.",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "hydrostatic-invariance",
      title: "Hydrostatic Pressure vs von Mises J2 Invariance",
      bridgePages: [
        {
          id: "bridge-mohr-to-hydro",
          kicker: "Concept Bridge",
          title: "Splitting All-Around Pressure From Shape-Distorting Shear",
          body: "Step 1 showed how rotating a slice trades normal pull $\\sigma_n$ for sliding shear $\\tau_n$. Now **Mohr's circle** opens on the right panel (with $+\\tau_n$ pointing downward so counterclockwise cut turns $\\theta$ match counterclockwise $2\\theta$ motion around the circle).\n\nAny stress tensor splits cleanly into two parts: uniform **hydrostatic mean pressure** $\\sigma_m\\mathbf{I}$ (all-around underwater squeezing) and shape-changing **deviatoric stress** $\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}$. Because ductile metal slip depends solely on $J_2 = \\frac{1}{2}\\mathbf{s}:\\mathbf{s}$ and $\\sigma_{\\text{vM}} = \\sqrt{3 J_2}$, external pressure slides the circle horizontally without altering its radius. Next, put that invariance to the test.",
          callout: "Adding external pressure $-p\\mathbf{I}$ translates Mohr's circle leftward along $\\sigma_n$ while keeping radius $R$ and $\\sigma_{\\text{vM}}$ strictly fixed.",
          presetPatch: { mode: "mohr", sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 40, nu: 0.3, slenderness: 12 },
          visibleLayers: ["cauchy", "mohr"],
          focusHandles: [],
          hudIndices: [4, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On the right panel, Mohr's circle starts at zero external water pressure ($p = 0\\text{ MPa}$) around the loaded biaxial steel state, with green von Mises stress $\\sigma_{\\text{vM}}$ showing current distortional yield risk.\n\nA deep-sea vehicle designer warns that submerging this already-stressed steel housing under `80 MPa` or more of uniform external ocean pressure ($-p\\mathbf{I}$) will push the metal dramatically closer to ductile yielding because total compressive stresses grow strongly negative.\n\nTest that warning in the deep-pressure regime ($p \\ge 80\\text{ MPa}$) and observe how Mohr's circle radius $R$ and $\\sigma_{\\text{vM}}$ respond.",
      tryPrompt:
        "Test the designer's yield warning under heavy uniform hydrostatic compression ($p \\ge 80\\text{ MPa}$) and check whether circle radius $R$ and von Mises stress $\\sigma_{\\text{vM}}$ change.",
      presetPatch: {
        mode: "mohr",
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0,
        nu: 0.3,
        slenderness: 12
      },
      visibleControls: ["hydrostaticP"],
      visibleLayers: ["cauchy", "mohr"],
      focusHandles: ["mohr_center", "mohr_point", "cut_angle"],
      hudIndices: [4, 3, 1],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reach a heavy uniform hydrostatic pressure regime ($p \\ge 80\\text{ MPa}$) to test whether von Mises yield risk changes.",
        hint: "When uniform 3D pressure $-p\\mathbf{I}$ subtracts the same scalar $p$ from every principal normal stress, what happens to differences like $(\\sigma_1 - \\sigma_2)$ inside radius $R$ and deviatoric stress $\\mathbf{s}$?",
        check: (_sim, params) => Number(params.hydrostaticP ?? 0) >= 80,
        progressText: (sim, params) => {
          const m = evalMohr(sim, params);
          return `p = ${Number(params.hydrostaticP ?? 0).toFixed(0)} MPa · σ_vM = ${m.vonMises.toFixed(1)} MPa (invariant)`;
        },
        insight:
          "Adding $-p\\mathbf{I}$ shifts mean stress $\\sigma_m$ without altering deviatoric stress $\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}$, leaving $J_2$ and von Mises unchanged."
      },
      takeaway:
        "Hydrostatic pressure shifts Mohr's circle horizontally without altering its radius $R$ or the deviatoric $J_2$ von Mises stress.",
      whyExplanation:
        "You just refuted the ductile-yield warning on Mohr's circle. Because 3D hydrostatic pressure $-p\\mathbf{I}$ shifts every normal component equally, $p$ cancels identically out of deviatoric stress $\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}$, leaving circle radius $R$, $J_2$, and $\\sigma_{\\text{vM}}$ strictly invariant for ductile metals. The honest material caveat is that pressure-sensitive soils, rock, and concrete obey Mohr-Coulomb or Drucker-Prager failure laws where confining compression *does* change shear strength. Next, we move from point stress to finite-element locking on a full cantilever beam.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Hydrostatic-Deviatoric J2 Split",
        formula:
          "\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}, \\qquad J_2 = \\tfrac{1}{2}\\mathbf{s}:\\mathbf{s}, \\qquad \\sigma_{\\text{vM}} = \\sqrt{3 J_2}",
        note: "Uniform pressure $-p\\mathbf{I}_3$ shifts all normal components equally, canceling out of every deviatoric stress difference.",
        citations: ["simo1998"]
      }
    },
    {
      id: "shear-locking",
      title: "Q4 Shear Locking in Slender Beams",
      bridgePages: [
        {
          id: "bridge-mohr-to-q4",
          kicker: "Concept Bridge 1 of 2",
          title: "From Point Stress Tensors to a 4x2 Q4 Cantilever Mesh",
          body: "Steps 1 and 2 analyzed stress at one point in plane stress ($\\sigma_{zz} = 0$). Now we build a full clamped cantilever beam discretized into a `4×2` mesh of bilinear 4-node quadrilaterals (`Q4`) evaluated at `2×2` internal Gauss points under **plane strain** ($\\varepsilon_{zz} = 0$, effective modulus $E' = E / (1 - \\nu^2)$).\n\nThe faint dashed curve marks the exact analytical **Timoshenko** beam bending (Euler-Bernoulli curvature plus transverse shear with factor $\\kappa = 5/6$, shear modulus $G$, cross-section area $A$, and inertia $I$). Watch how closely the red `Full 2×2 Q4` mesh matches that exact curve on a chunky beam before we test slender geometries.",
          callout: "Compare the red `Full 2×2 Q4` mesh against the dashed Timoshenko exact bending curve as beam slenderness changes.",
          presetPatch: { mode: "locking", nu: 0.3, slenderness: 12, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
          visibleLayers: ["beam", "sweep"],
          focusHandles: [],
          hudIndices: [0, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        },
        {
          id: "bridge-q4-to-shear",
          kicker: "Concept Bridge 2 of 2",
          title: "Why Straight-Edged Q4 Quads Invent Fake Shear When Slender",
          body: "Keep Poisson's ratio fixed at ordinary steel ($\\nu = 0.30$) so incompressibility is not yet in play. When a real slender beam bends, its top and bottom edges curve smoothly into circular arcs while cross-sections stay perpendicular to the centerline with almost zero shear.\n\nA bilinear `Q4` element, however, only has straight edges! Forcing straight-edged trapezoids to imitate bending creates nonzero **parasitic transverse shear** $\\gamma_{xy}$ at its `2×2` off-center Gauss points. As slenderness $L/t$ grows, that fake shear energy scales as $(L/t)^2$ relative to bending and locks the red mesh almost rigid. Next, put that locking scaling to the test.",
          callout: "At ordinary steel $\\nu = 0.30$, increasing slenderness $L/t$ triggers severe numerical shear locking in full `2×2` Q4 elements.",
          presetPatch: { mode: "locking", nu: 0.3, slenderness: 28, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
          visibleLayers: ["beam", "sweep"],
          focusHandles: [],
          hudIndices: [0, 2, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "On screen right now, the stubby steel cantilever starts at slenderness $L/t = 8$ with ordinary compressible Poisson's ratio ($\\nu = 0.30$). The red `Full 2×2 Q4` mesh still deflects reasonably close to the dashed exact Timoshenko solution.\n\nAn FEA beginner inspects this chunky baseline and argues that because steel ($\\nu = 0.30$ is far below incompressible `0.5`) is comfortably compressible, standard `2×2` Q4 elements will stay accurate on any beam geometry regardless of slenderness.\n\nFalsify that claim in the highly slender regime ($L/t \\ge 36$) and check the locking stiffness inflation.",
      tryPrompt:
        "Falsify the compressible-accuracy claim at fixed $\\nu = 0.30$ by probing the highly slender beam regime ($L/t \\ge 36$) and comparing red `Full 2×2 Q4` against exact Timoshenko bending.",
      presetPatch: {
        mode: "locking",
        nu: 0.3,
        slenderness: 8,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      },
      visibleControls: ["slenderness"],
      visibleLayers: ["beam", "sweep"],
      focusHandles: ["beam_slenderness"],
      hudIndices: [0, 2, 4, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Reach the highly slender beam regime ($L/t \\ge 36$) at ordinary $\\nu = 0.30$ to expose severe `Full 2×2 Q4` shear locking.",
        hint: "Why does forcing straight-edged bilinear Q4 quads to imitate curved beam bending create parasitic shear whose energy scales as $(L/t)^2$ relative to true bending?",
        check: (_sim, params) => Number(params.slenderness ?? 8) >= 36,
        progressText: (_sim, params) => {
          const q4 = evalCantilever(params);
          return `L/t = ${Number(params.slenderness ?? 8).toFixed(0)} · ν = ${Number(params.nu ?? 0.3).toFixed(2)} · Full Q4 = ${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}% exact`;
        },
        insight:
          "As $L/t$ grows at fixed $\\nu = 0.30$, parasitic shear $\\gamma_{xy}$ at the `2×2` Gauss points locks the red Q4 beam far below exact Timoshenko bending."
      },
      takeaway:
        "Full `2×2` quadrature on bilinear Q4 elements suffers severe shear locking in slender beams even at ordinary $\\nu = 0.30$.",
      whyExplanation:
        "You just refuted the compressible-safety claim by triggering severe **shear locking** at $\\nu = 0.30$. Real thin steel rulers bend effortlessly; this order-of-magnitude stiffening is a purely numerical discretization artifact caused by bilinear shape functions lacking quadratic $x^2$ vertical curvature, trapping parasitic shear $\\gamma_{xy} \\neq 0$ at the `2×2` off-center Gauss points whose penalty scales as $(L/t)^2$. Next, we add near-incompressibility and test the `SRI / B-bar` cure.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Timoshenko Beam & Shear Locking Ratio",
        formula:
          "\\delta_{\\text{Timoshenko}} = \\frac{P L^3}{3 E' I} + \\frac{P L}{\\kappa G A}, \\qquad E' = \\frac{E}{1 - \\nu^2}",
        note: "As $L/t$ grows, parasitic transverse shear $\\gamma_{xy}$ at $2\\times 2$ Gauss points scales as $(L/t)^2$ relative to bending, locking the element.",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "volumetric-locking",
      title: "Volumetric Locking & SRI / B-bar Cure",
      bridgePages: [
        {
          id: "bridge-shear-to-vol",
          kicker: "Concept Bridge",
          title: "Incompressible Volumetric Locking & the SRI / B-bar Cure",
          body: "Step 3 exposed **shear locking** from high slenderness at ordinary $\\nu = 0.30$. Now hold slenderness fixed and push **Poisson's ratio** $\\nu$ toward incompressible rubber ($\\nu \\to 0.5$). As $1 - 2\\nu \\to 0$, the bulk Lamé parameter $\\lambda = E\\nu / ((1 + \\nu)(1 - 2\\nu))$ diverges to infinity, turning all four `2×2` volume-conservation checks inside each quad into rigid locks (**volumetric locking**).\n\nSimply dropping all integration to `1` center point would unlock bending at the price of floppy zero-energy **hourglass** zigzags. Instead, the green **Selective Reduced Integration (`SRI / B-bar`)** mesh averages volumetric and shear strains at `1` center point ($\\bar{\\mathbf{B}}$) while keeping full `2×2` sampling on deviatoric bending $\\mathbf{D}_{\\text{dev}}$. Next, test this cure near $\\nu \\to 0.5$.",
          callout: "Green `SRI / B-bar` eliminates both shear and volumetric locking while `2×2` deviatoric sampling prevents hourglass wobbles.",
          presetPatch: {
            mode: "locking",
            nu: 0.3,
            slenderness: 30,
            sigmaXx: 80,
            sigmaYy: 20,
            tauXy: 35,
            hydrostaticP: 0
          },
          visibleLayers: ["beam", "sweep", "sriMesh"],
          focusHandles: [],
          hudIndices: [1, 0, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Right now at $L/t = 30$ and $\\nu = 0.30$, the green **Selective Reduced Integration (`SRI / B-bar`)** mesh hugs the dashed exact Timoshenko curve while the red `Full 2×2 Q4` mesh already lags from shear locking.\n\nA materials engineer plans to simulate a near-incompressible rubber seal ($\\nu \\ge 0.49$) and worries that because the Lamé bulk modulus $\\lambda = E\\nu / ((1 + \\nu)(1 - 2\\nu))$ diverges toward infinity, *every* 4-node quadrilateral mesh must lock completely rigid.\n\nTest that claim in the near-incompressible regime ($\\nu \\ge 0.49$) by contrasting red `Full 2×2 Q4` against green `SRI / B-bar`, then answer the Concept Check.",
      tryPrompt:
        "Test the universal-locking claim near incompressibility ($\\nu \\ge 0.49$) by comparing red `Full 2×2 Q4` against green `SRI / B-bar`, then answer the Concept Check.",
      presetPatch: {
        mode: "locking",
        nu: 0.3,
        slenderness: 30,
        sigmaXx: 80,
        sigmaYy: 20,
        tauXy: 35,
        hydrostaticP: 0
      },
      visibleControls: ["nu", "slenderness"],
      visibleLayers: ["beam", "sweep", "sriMesh"],
      focusHandles: ["nu_slider", "beam_slenderness"],
      hudIndices: [1, 0, 2, 3],
      usesClock: false,
      autoPlay: false,
      resetSimOnEnter: true,
      goal: {
        prompt: "Enter the near-incompressible regime ($\\nu \\ge 0.49$) to contrast volumetric locking in full quadrature against `SRI / B-bar` accuracy.",
        hint: "As $1 - 2\\nu \\to 0$ drives $\\lambda \\to \\infty$, how many incompressibility constraints per quad does `2×2` full integration enforce compared to `1`-point centroid volumetric integration?",
        check: (_sim, params) => Number(params.nu ?? 0.3) >= 0.49,
        progressText: (_sim, params) => {
          const q4 = evalCantilever(params);
          return `ν = ${Number(params.nu ?? 0.3).toFixed(3)} · Full Q4 = ${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}% · SRI = ${(q4.sriQ4.normalizedDeflection * 100).toFixed(1)}%`;
        },
        insight:
          "As $\\nu \\to 0.5$, diverging $\\lambda$ locks all four `2×2` Gauss points, whereas 1-point volumetric and shear SRI restores near-exact bending."
      },
      microCheck: {
        question:
          "A finite-element developer notices that `1`-point centroid integration cures both shear and volumetric locking on a rubber Q4 mesh ($\\nu = 0.499$), so they decide to integrate the ENTIRE stiffness matrix (deviatoric, volumetric, and shear) at `1` center Gauss point without stabilization to run `4x` faster. What pathology will corrupt their mesh?",
        options: [
          "The mesh will suffer even stiffer volumetric locking than `2×2` full quadrature.",
          "Uniform `1`-point integration drops element stiffness rank from `5` to `3`, admitting zero-energy bowtie hourglass zigzags that produce zero strain at the centroid.",
          "The Lamé parameter $\\lambda$ turns negative whenever evaluated at the element centroid.",
          "The element loses rigid-body rotational invariance and invents phantom hydrostatic pressure."
        ],
        correctIndex: 1,
        hint: "What strain does an alternating bowtie deformation produce at the exact geometric center $(\\xi, \\eta) = (0, 0)$ of a 4-node quadrilateral?",
        explanation:
          "A 2D Q4 element has `5` non-rigid deformation modes, yet evaluating the full stiffness at `1` center point yields rank `3`, leaving `2` zero-energy hourglass modes invisible at the centroid. `SRI / B-bar` keeps `2×2` sampling on $\\mathbf{D}_{\\text{dev}}$ to preserve rank `5` while `1`-point $\\mathbf{D}_{\\text{vol}} + \\mathbf{D}_{\\text{shear}}$ cures both locks."
      },
      takeaway:
        "Selective Reduced Integration (`SRI / B-bar`) cures both shear and volumetric Q4 locking while maintaining full deviatoric rank stability.",
      whyExplanation:
        "You just refuted the universal-locking claim and demonstrated the canonical `SRI / B-bar` cure. As $\\nu \\to 0.5$ sends $\\lambda \\to \\infty$, `2×2` full quadrature imposes `4` volume-conservation locks per quad (exhausting nodal freedom), whereas centroid-averaged $\\bar{\\mathbf{B}}$ reduces that to `1` constraint per quad while `2×2` deviatoric sampling prevents zero-energy hourglass zigzags. The engineering tradeoff in explicit crash codes is often choosing `1`-point elements plus explicit hourglass control to cut FLOPs `4x`. Next, Lab 3.5 examines why thin metal shells prefer buckling and accordion folding.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Selective Reduced Integration (SRI / B-bar)",
        formula:
          "\\mathbf{K}_{\\text{SRI}} = \\sum_{g=1}^{4} w_g \\mathbf{B}_g^T \\mathbf{D}_{\\text{dev}} \\mathbf{B}_g J_g + 4\\,\\mathbf{B}_0^T (\\mathbf{D}_{\\text{vol}} + \\mathbf{D}_{\\text{shear}}) \\mathbf{B}_0 J_0",
        note: "Splitting deviatoric bending ($2\\times 2$) from volumetric and shear ($1\\times 1$) recovers exact Timoshenko deflection even at $\\nu = 0.499$.",
        citations: ["hughes2000fem", "acary2008"]
      }
    }
  ],
  masteryQuiz: [
    {
      id: "lab34-q1",
      kicker: "Concept Check",
      title: "Maximum Internal Shear Under Pure Uniaxial Tension",
      question:
        "A steel bar is pulled in pure uniaxial tension with $\\sigma_{xx} = 100\\text{ MPa}$, $\\sigma_{yy} = 0$, and $\\tau_{xy} = 0$. A student predicts zero shear stress on every internal cut plane because no external shear was applied. What is the actual maximum internal shear stress $\\tau_{\\max}$, and at what physical cut angle $\\theta$ does it occur?",
      options: [
        "`0 MPa` at every angle, because $\\tau_{xy} = 0$ eliminates all shear components.",
        "`100 MPa` at $\\theta = 90^\\circ$, matching the applied axial tension.",
        "`50 MPa` at $\\theta = 45^\\circ$, because Mohr's circle has radius $R = (100 - 0)/2 = 50\\text{ MPa}$ and its peak sits $2\\theta = 90^\\circ$ away from the horizontal axis.",
        "`50 MPa` at $\\theta = 90^\\circ$, because Mohr's circle sweeps at $1\\theta$ rather than $2\\theta$."
      ],
      correctIndex: 2,
      hint: "Compute center $C = (\\sigma_{xx}+\\sigma_{yy})/2$ and radius $R = (\\sigma_{xx}-\\sigma_{yy})/2$, then divide the $90^\\circ$ Mohr-circle angle to the top/bottom shear pole by `2`?",
      explanation:
        "Uniaxial tension $\\sigma_{xx} = 100\\text{ MPa}$ produces a Mohr's circle centered at $C = 50\\text{ MPa}$ with radius $R = \\tau_{\\max} = 50\\text{ MPa}$. The peak shear poles lie $2\\theta = 90^\\circ$ from the principal axis, corresponding to physical diagonal planes at $\\theta = 45^\\circ$.",
      presetPatch: { mode: "mohr", sigmaXx: 75, sigmaYy: 15, tauXy: 35, hydrostaticP: 0, nu: 0.3, slenderness: 12 },
      visibleLayers: ["cauchy", "mohr"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q2",
      kicker: "Concept Check",
      title: "Orthogonal Principal Planes on Mohr's Circle",
      question:
        "For any 2D symmetric Cauchy stress tensor with $\\sigma_1 \\neq \\sigma_2$, how far apart are the two zero-shear principal planes physically, and how far apart are their corresponding points on Mohr's circle?",
      options: [
        "`90°` apart physically because symmetric eigenvectors are orthogonal, and `180°` apart across a diameter on Mohr's circle due to the $2\\theta$ transformation.",
        "`45°` apart physically and `90°` apart on Mohr's circle.",
        "`90°` apart physically and `90°` apart on Mohr's circle.",
        "`180°` apart physically and `360°` (coincident) on Mohr's circle."
      ],
      correctIndex: 0,
      hint: "Because $\\boldsymbol{\\sigma} = \\boldsymbol{\\sigma}^T$ is symmetric, what angle separates its two eigenvectors $\\mathbf{n}_1$ and $\\mathbf{n}_2$, and what is twice that angle on Mohr's circle?",
      explanation:
        "The spectral theorem guarantees that a symmetric tensor's eigenvectors are orthogonal (`90°` apart in physical space). Because Mohr's circle maps physical angle $\\theta$ to central angle $2\\theta$, the two zero-shear intercepts $(\\sigma_1, 0)$ and $(\\sigma_2, 0)$ sit exactly `180°` apart.",
      presetPatch: { mode: "mohr", sigmaXx: 75, sigmaYy: 15, tauXy: 35, hydrostaticP: 0, nu: 0.3, slenderness: 12 },
      visibleLayers: ["cauchy", "mohr"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q3",
      kicker: "Concept Check",
      title: "2D Equal Biaxial Compression vs True 3D Hydrostatic Pressure",
      question:
        "An engineer squeezes a thin metal sheet equally in-plane ($\\sigma_{xx} = \\sigma_{yy} = -100\\text{ MPa}$) while leaving its top and bottom faces free ($\\sigma_{zz} = 0$), and claims $\\sigma_{\\text{vM}} = 0$ because the in-plane Mohr's circle shrinks to radius $R = 0$. What is the flaw in their claim?",
      options: [
        "Equal in-plane compression doubles the in-plane Mohr's circle radius to $R = 100\\text{ MPa}$.",
        "Von Mises stress only applies to tensile states and is undefined when $\\sigma_{xx} < 0$.",
        "Plane stress sets $\\sigma_m = -100\\text{ MPa}$, which makes $\\sigma_{\\text{vM}} = 200\\text{ MPa}$.",
        "Because $\\sigma_{zz} = 0 \\neq -100\\text{ MPa}$, this is NOT 3D hydrostatic pressure; out-of-plane stress differences $(\\sigma_1 - \\sigma_3) = -100\\text{ MPa}$ give $\\sigma_{\\text{vM}} = 100\\text{ MPa}$."
      ],
      correctIndex: 3,
      hint: "Substitute $\\sigma_1 = -100$, $\\sigma_2 = -100$, and $\\sigma_3 = 0$ into the 3D von Mises formula $\\sqrt{\\frac{1}{2}[(\\sigma_1-\\sigma_2)^2 + (\\sigma_2-\\sigma_3)^2 + (\\sigma_3-\\sigma_1)^2]}$: does it vanish?",
      explanation:
        "True 3D hydrostatic pressure requires equal stress along all three axes ($\\sigma_1 = \\sigma_2 = \\sigma_3 = -p$). With $\\sigma_3 = 0$, the out-of-plane differences $\\sigma_1 - \\sigma_3 = \\sigma_2 - \\sigma_3 = -100\\text{ MPa}$ drive real through-thickness shear and yield $\\sigma_{\\text{vM}} = 100\\text{ MPa}$.",
      presetPatch: { mode: "mohr", sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 90, nu: 0.3, slenderness: 12 },
      visibleLayers: ["cauchy", "mohr"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q4",
      kicker: "Concept Check",
      title: "Scaling of Lamé Bulk Modulus Near Incompressibility",
      question:
        "When Poisson's ratio rises from $\\nu = 0.45$ to $\\nu = 0.495$ at fixed Young's modulus $E$, approximately how much larger does the Lamé parameter $\\lambda = E\\nu / ((1 + \\nu)(1 - 2\\nu))$ grow, and how does that affect `Full 2×2 Q4` elements?",
      options: [
        "It grows by about `10%`, causing only a minor `10%` stiffening of the Q4 beam.",
        "It grows roughly `10x` larger because $1 - 2\\nu$ shrinks `10x` from `0.10` to `0.01`, turning all four `2×2` Gauss-point volume checks per quad into severe volumetric locks.",
        "It shrinks by `10x` because $1 + \\nu$ grows in the denominator, making the beam artificially floppy.",
        "It stays finite and bounded by $E$ even at $\\nu = 0.500$, so only shear locking occurs."
      ],
      correctIndex: 1,
      hint: "Compare the denominator factor $(1 - 2\\nu)$ at $\\nu = 0.45$ versus $\\nu = 0.495$: by what factor does $(1 - 2\\nu)$ shrink?",
      explanation:
        "Moving from $\\nu = 0.45$ to $\\nu = 0.495$ shrinks $1 - 2\\nu$ tenfold (from `0.10` to `0.01`), amplifying $\\lambda$ by roughly `10.7x`. That huge bulk penalty enforces $\\nabla\\cdot\\mathbf{u} = 0$ at all four Gauss points per cell, locking bilinear bending.",
      presetPatch: { mode: "locking", nu: 0.495, slenderness: 32, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
      visibleLayers: ["beam", "sweep"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q5",
      kicker: "Concept Check",
      title: "Why Steel Crash Meshes Still Need Locking Cures",
      question:
        "An engineer argues that because automotive steel has an elastic Poisson's ratio of only $\\nu = 0.30$, `Full 2×2 Q4` elements in a car crash simulation will never suffer volumetric locking. Connecting Lab 3.1 and Lab 3.4, what is the flaw in their claim?",
      options: [
        "Steel's elastic Poisson's ratio automatically jumps to `0.499` whenever temperature rises slightly.",
        "Volumetric locking only occurs when $\\nu = 0.30$ and disappears above `0.45`.",
        "Once steel yields under $J_2$ plasticity, plastic slip is strictly volume-preserving ($\\det F_p = 1$), driving the effective elastoplastic tangent $\\nu_{\\text{ep}} \\to 0.5$ and triggering volumetric locking alongside slender shear locking.",
        "Explicit crash codes invert the sign of $\\nu$ so compressible steel behaves like an expanding foam."
      ],
      correctIndex: 2,
      hint: "Recall from Lab 3.1 what volume constraint $\\det F_p = 1$ enforces during ductile metal plastic flow: what effective Poisson's ratio does incompressible plastic slip approach?",
      explanation:
        "Even though elastic steel has $\\nu = 0.30$, isochoric $J_2$ plastic flow ($\\det F_p = 1$) enforces near-zero volume change at every yielding Gauss point ($\\nu_{\\text{ep}} \\to 0.5$). That makes `SRI / B-bar` or hourglass-stabilized reduced integration essential for both rubber and plastic steel crashworthiness.",
      presetPatch: { mode: "locking", nu: 0.499, slenderness: 30, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
      visibleLayers: ["beam", "sweep", "sriMesh"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-intro-1-hook",
      slideIds: ["intro-0-overview", "intro-1-hook"],
      title: "Cauchy's Stress Theorem and Symmetry of the Stress Tensor",
      category: "theory",
      markdown:
        "Cauchy's tetrahedron proof shows that surface traction $\\mathbf{t}(\\mathbf{n})$ across any cut with unit normal $\\mathbf{n}$ must be linear in $\\mathbf{n}$ via a second-order tensor $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ [@simo1998]. Balancing angular momentum on a shrinking cube forces $\\boldsymbol{\\sigma} = \\boldsymbol{\\sigma}^T$ ($\\tau_{xy} = \\tau_{yx}$) in standard nonpolar continua, reducing 2D stress to three numbers and guaranteeing real orthogonal principal directions (whereas Cosserat micropolar continua allow asymmetric stress).",
      formula: "\\mathbf{t}(\\mathbf{n}) = \\boldsymbol{\\sigma}\\mathbf{n}, \\qquad \\boldsymbol{\\sigma} = \\boldsymbol{\\sigma}^T",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-2-mohr",
      slideId: "intro-2-mohr-2theta",
      title: "Double-Angle Identities and the Mohr Circle Construction",
      category: "theory",
      markdown:
        "Projecting $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ onto the rotated normal $\\mathbf{n} = (\\cos\\theta, \\sin\\theta)^T$ and tangent $\\mathbf{m} = (-\\sin\\theta, \\cos\\theta)^T$ and applying $\\cos^2\\theta = \\frac{1}{2}(1 + \\cos 2\\theta)$ eliminates $\\theta$ into $(\\sigma_n - C)^2 + \\tau_n^2 = R^2$ [@hughes2000fem]. The center $C = \\frac{1}{2}(\\sigma_{xx} + \\sigma_{yy})$ and radius $R = \\sqrt{(\\frac{\\sigma_{xx}-\\sigma_{yy}}{2})^2 + \\tau_{xy}^2}$ are rotational invariants.",
      formula: "(\\sigma_n - C)^2 + \\tau_n^2 = R^2, \\qquad \\sigma_{1,2} = C \\pm R",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-3-hydrostatic",
      slideId: "intro-3-hydrostatic",
      title: "Hydrostatic-Deviatoric Split and J2 Invariance",
      category: "theory",
      markdown:
        "In 3D continuum mechanics, mean stress $\\sigma_m = \\frac{1}{3}\\operatorname{tr}(\\boldsymbol{\\sigma})$ governs elastic volume change via bulk modulus $K = E / (3(1 - 2\\nu))$, whereas traceless deviatoric stress $\\mathbf{s} = \\boldsymbol{\\sigma} - \\sigma_m\\mathbf{I}$ governs distortion [@simo1998]. Because adding $-p\\mathbf{I}_3$ shifts $\\sigma_m \\mapsto \\sigma_m - p$ identically in all three directions, $\\mathbf{s}$, $J_2 = \\frac{1}{2}\\mathbf{s}:\\mathbf{s}$, and $\\sigma_{\\text{vM}} = \\sqrt{3J_2}$ are strictly pressure-invariant.",
      formula: "\\mathbf{s} = \\boldsymbol{\\sigma} - \\tfrac{1}{3}\\operatorname{tr}(\\boldsymbol{\\sigma})\\mathbf{I}, \\qquad J_2 = \\tfrac{1}{2}\\mathbf{s}:\\mathbf{s}, \\qquad \\sigma_{\\text{vM}} = \\sqrt{3 J_2}",
      citations: ["simo1998"]
    },
    {
      id: "dd-intro-4-q4",
      slideId: "intro-4-q4-gauss",
      title: "Plane Strain vs Plane Stress and Isoparametric Q4 Quadrature",
      category: "theory",
      markdown:
        "In **plane stress** ($\\sigma_{zz} = 0$, thin sheets), out-of-plane thinning relieves lateral stiffness; in **plane strain** ($\\varepsilon_{zz} = 0$, thick beams and dams), restrained out-of-plane expansion raises effective bending modulus to $E' = E / (1 - \\nu^2)$ [@hughes2000fem]. Isoparametric Q4 elements map the reference square $[-1,1]^2$ via bilinear shape functions $N_a(\\xi, \\eta) = \\frac{1}{4}(1 + \\xi_a\\xi)(1 + \\eta_a\\eta)$ and integrate stiffness numerically using $2\\times 2$ Gauss points at $(\\pm 1/\\sqrt{3}, \\pm 1/\\sqrt{3})$.",
      formula: "\\mathbf{K}_e = \\int_{-1}^{1}\\!\\int_{-1}^{1} \\mathbf{B}^T \\mathbf{D} \\mathbf{B}\\,\\det(\\mathbf{J})\\,d\\xi\\,d\\eta \\approx \\sum_{g=1}^{4} w_g \\mathbf{B}_g^T \\mathbf{D} \\mathbf{B}_g J_g",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-5-locks",
      slideId: "intro-5-two-locks",
      title: "Constraint Counting for Shear and Volumetric Locking",
      category: "theory",
      markdown:
        "In a `2×2` mesh of Q4 elements, each added element contributes roughly `2` new free nodes (`4` scalar DOFs) in 2D. Under near-incompressibility ($\\nu \\to 0.5$), `2×2` integration enforces `4` independent $\\nabla\\cdot\\mathbf{u} = 0$ constraints per cell, matching or exceeding the available DOFs and leaving a trivial zero-displacement solution (**volumetric locking**) [@hughes2000fem]. Separately, bilinear interpolation under pure bending produces nonzero $\\gamma_{xy} \\propto \\xi$, causing **shear locking** at any $\\nu$ as $L/t \\to \\infty$.",
      formula: "\\lambda = \\frac{E\\,\\nu}{(1 + \\nu)(1 - 2\\nu)} \\xrightarrow{\\nu \\to 0.5} \\infty, \\qquad \\frac{K_{\\text{shear,parasitic}}}{K_{\\text{bend}}} \\propto \\left(\\frac{L}{t}\\right)^2",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-intro-6-sri",
      slideId: "intro-6-sri-bbar",
      title: "Hourglass Rank Deficiency vs Selective Reduced Integration",
      category: "architecture",
      markdown:
        "A 4-node 2D quad has `8` total nodal DOFs: `3` rigid-body modes, `3` constant-strain modes, and `2` bending/hourglass modes [@hughes2000fem]. Evaluating the full stiffness at `1` center Gauss point yields rank `3` instead of `5`, leaving `2` zero-energy hourglass modes that corrupt meshes with checkerboard zigzags. `SRI` / `B-bar` restores full rank `5` via `2×2` deviatoric integration while enforcing only `1` average volumetric/shear constraint per element.",
      formula: "\\operatorname{rank}(\\mathbf{K}_{1\\times 1}) = 3 < 5 = \\operatorname{rank}(\\mathbf{K}_{\\text{SRI}})",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-step-1-mohr",
      slideId: "mohr-2theta",
      title: "Eigenvalue Interpretation and Degenerate Isotropic States",
      category: "theory",
      markdown:
        "Finding the cut angle $\\theta_p$ where shear traction $\\tau_n(\\theta_p) = 0$ is algebraically identical to solving the symmetric eigenvalue problem $\\boldsymbol{\\sigma}\\mathbf{n} = \\sigma\\mathbf{n}$ [@simo1998]. Whenever $\\sigma_1 \\neq \\sigma_2$, eigenvectors $\\mathbf{n}_1, \\mathbf{n}_2$ are uniquely orthogonal (`90°` apart physically, `180°` on Mohr's circle) via $\\tan(2\\theta_p) = 2\\tau_{xy}/(\\sigma_{xx}-\\sigma_{yy})$; at equal biaxial stress ($R = 0$), every direction is principal and $\\operatorname{atan2}(0,0)$ becomes indeterminate.",
      formula: "\\boldsymbol{\\sigma}\\mathbf{n}_i = \\sigma_i\\mathbf{n}_i, \\qquad \\tan(2\\theta_p) = \\frac{2\\tau_{xy}}{\\sigma_{xx} - \\sigma_{yy}}",
      citations: ["simo1998"]
    },
    {
      id: "dd-bridge-1-hydro",
      slideId: "bridge-mohr-to-hydro",
      title: "Pressure-Insensitive Metals vs Pressure-Sensitive Soils and Concrete",
      category: "theory",
      markdown:
        "While ductile metals obey pressure-independent $J_2$ (von Mises) or Tresca ($R = \\tau_{\\max}$) yield laws, granular materials such as soil, rock, and concrete obey **Mohr-Coulomb** or **Drucker-Prager** failure envelopes [@acary2008]. In those materials, increasing confining hydrostatic pressure $-p\\mathbf{I}$ pushes Mohr's circle leftward into stronger compression and raises shear strength by clamping micro-cracks shut.",
      formula: "\\tau_{\\text{fail}} = c + \\sigma_n^{\\text{comp}}\\tan\\phi \\quad (\\text{Mohr-Coulomb}) \\quad \\text{vs} \\quad \\sqrt{3J_2} = \\sigma_y \\quad (\\text{von Mises})",
      citations: ["acary2008", "simo1998"]
    },
    {
      id: "dd-step-2-hydro",
      slideId: "hydrostatic-invariance",
      title: "Plane-Stress 3D von Mises Formula Under External Pressure",
      category: "theory",
      markdown:
        "When uniform 3D hydrostatic pressure $-p\\mathbf{I}_3$ acts on all three axes (including $\\sigma_{zz} = -p$), all three principal stress differences $\\sigma_1 - \\sigma_2$, $\\sigma_2 - \\sigma_3$, and $\\sigma_3 - \\sigma_1$ cancel $p$ identically [@simo1998]. By contrast, applying compression only in the 2D plane while leaving $\\sigma_{zz} = 0$ is NOT true 3D hydrostatic pressure and does alter out-of-plane shear $\\frac{1}{2}|\\sigma_1 - \\sigma_3|$.",
      formula: "\\sigma_{\\text{vM}} = \\sqrt{\\frac{(\\sigma_1 - \\sigma_2)^2 + (\\sigma_2 - \\sigma_3)^2 + (\\sigma_3 - \\sigma_1)^2}{2}}",
      citations: ["simo1998"]
    },
    {
      id: "dd-bridge-2-q4",
      slideId: "bridge-mohr-to-q4",
      title: "Timoshenko Beam Theory and Shear Correction Factor 5/6",
      category: "theory",
      markdown:
        "Classical Euler-Bernoulli theory predicts tip deflection $\\delta_{\\text{EB}} = P L^3 / (3 E' I)$ by assuming cross-sections remain plane and perpendicular to the neutral axis. Timoshenko theory adds transverse shear deflection $\\delta_{\\text{shear}} = P L / (\\kappa G A)$ where $\\kappa = 5/6$ corrects for the parabolic shear stress distribution across a rectangular section [@hughes2000fem]. For chunky beams ($L/t = 4$), shear accounts for over `15%` of tip deflection; for slender beams ($L/t = 40$), bending dominates over `99%`.",
      formula: "\\frac{\\delta_{\\text{shear}}}{\\delta_{\\text{EB}}} = \\frac{3 E' I}{\\kappa G A L^2} = \\frac{1}{2\\kappa(1 - \\nu)}\\left(\\frac{t}{L}\\right)^2",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-bridge-3-shear",
      slideId: "bridge-q4-to-shear",
      title: "Why Bilinear Shape Functions Cannot Represent Pure Bending",
      category: "theory",
      markdown:
        "Exact pure bending of a rectangular cell requires horizontal displacement $u \\propto x y$ and quadratic vertical deflection $v \\propto x^2$ so that $\\gamma_{xy} = u_{,y} + v_{,x} = 0$ everywhere [@hughes2000fem]. Because bilinear Q4 interpolation lacks the $x^2$ monomial in $v$, pure end rotation forces $u_{,y} \\propto \\xi$ while $v_{,x} = 0$ at the four off-center Gauss points $(\\pm 1/\\sqrt{3}, \\pm 1/\\sqrt{3})$, trapping artificial shear energy that dominates bending as $(L/t)^2$.",
      formula: "\\gamma_{xy}^{\\text{Q4}}(\\xi, \\eta) = \\frac{\\partial u}{\\partial y} + \\frac{\\partial v}{\\partial x} \\neq 0 \\quad \\text{even under pure bending moment } M",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-step-3-shear",
      slideId: "shear-locking",
      title: "Alternative Remedies: Incompatible Modes, Q8 Quads, and EAS",
      category: "architecture",
      markdown:
        "Besides Selective Reduced Integration, production FEA codes cure shear locking via higher-order quadratic `Q8`/`Q9` elements (which include $x^2$ bending polynomials directly), **incompatible bubble modes** (`QM6`), or **Enhanced Assumed Strain (`EAS`)** formulations that enrich internal strain fields without adding global mesh nodes [@hughes2000fem].",
      formula: "u_{\\text{QM6}}(\\xi,\\eta) = \\sum_{a=1}^{4} N_a u_a + (1 - \\xi^2)\\alpha_1 + (1 - \\eta^2)\\alpha_2",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-bridge-4-vol",
      slideId: "bridge-shear-to-vol",
      title: "Hughes B-bar Projection and Plastic Isochoric Locking",
      category: "architecture",
      markdown:
        "Volumetric locking does not affect rubber alone! As shown in Lab 3.1, ductile metal plasticity is strictly volume-preserving ($\\det F_p = 1$, effective tangent $\\nu_{\\text{ep}} \\to 0.5$) [@simo1998]. Hughes' $\\bar{\\mathbf{B}}$ **method** [@hughes2000fem] replaces the pointwise volumetric strain operator $\\mathbf{B}_{\\text{vol}}(\\xi, \\eta)$ with its element-averaged centroid value $\\bar{\\mathbf{B}}_{\\text{vol}}(0, 0)$, preventing plastic crash meshes from locking artificially.",
      formula: "\\bar{\\mathbf{B}} = \\mathbf{B}_{\\text{dev}}(\\xi,\\eta) + \\mathbf{B}_{\\text{vol}}(0,0)",
      citations: ["hughes2000fem", "simo1998"]
    },
    {
      id: "dd-step-4-vol",
      slideId: "volumetric-locking",
      title: "Explicit Crash Codes: 1-Point Reduced Integration + Hourglass Control",
      category: "systems",
      markdown:
        "While implicit structural solvers often use `SRI` / `B-bar` (`2×2` deviatoric + `1×1` volumetric/shear), explicit crash codes (OpenRadioss, LS-DYNA) frequently use ultra-fast `1`-point elements paired with explicit **Flanagan-Belytschko hourglass stabilization forces** to cut per-step FLOPs by `4x` while keeping hourglass energy audited below `5%` of internal plastic work [@hughes2000fem; @acary2008].",
      formula: "\\mathbf{K}_{\\text{SRI}} = \\sum_{g=1}^{4} w_g \\mathbf{B}_g^T \\mathbf{D}_{\\text{dev}} \\mathbf{B}_g J_g + 4\\,\\mathbf{B}_0^T (\\mathbf{D}_{\\text{vol}} + \\mathbf{D}_{\\text{shear}}) \\mathbf{B}_0 J_0",
      citations: ["hughes2000fem", "acary2008"]
    }
  ]
};
