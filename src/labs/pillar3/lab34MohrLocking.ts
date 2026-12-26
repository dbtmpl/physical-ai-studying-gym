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
      id: "intro-1-hook",
      kicker: "Stress & Elasticity",
      title: "Why Internal Forces Depend on How You Slice a Beam",
      body: "Pull straight on a steel bar and diagonal cracks still form at 45° where sliding shear peaks. On screen, a purple cut plane slices a loaded square block at angle `θ`, mapping the 2×2 **Cauchy stress matrix** `σ = [[σ_xx, τ_xy], [τ_xy, σ_yy]]` (`+σ` = tension pull, `-σ` = compression push, `+τ` = tangential shear) into surface force per unit area (**traction `t = σ n`**). Color arrows show blue normal pull `σ_n`, orange sliding shear `τ_n`, green total traction `t`, slate cut normal `n(θ)`, and the dashed principal axis `θ_p`.",
      callout: "One Cauchy stress matrix at a point yields different normal and shear forces depending on slice angle θ.",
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
      title: "Mohr's Circle, the 2θ Factor, and Downward +τ_n Convention",
      body: "On the right, **Mohr's circle** plots `(σ_n, τ_n)` for every cut angle at once, centered at mean stress `C = ½(σ_xx + σ_yy)` with radius `R = τ_max`. Notice the vertical axis draws **`+τ_n` pointing downward**! That textbook sign choice makes counterclockwise physical slice rotation `θ` match counterclockwise `2θ` sweeps around the circle: turning the cut `90°` lands on the perpendicular face (`180°` across the circle), crossing the horizontal axis at **principal stresses** `(σ₁, σ₂)` where shear `τ_n = 0`.",
      callout: "Drawing +τ_n downward keeps counterclockwise slice angle θ synchronized with counterclockwise 2θ motion on the circle.",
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
      body: "Sink a steel hull to the Mariana Trench (~110 MPa water pressure) and it squeezes uniformly from all sides without yielding. Mathematically, uniform **hydrostatic pressure `-p I`** (`I₃` = 3×3 identity matrix) shifts normal stresses equally, sliding Mohr's circle left without changing radius `R`. Plastic distortion depends solely on **deviatoric stress `s = σ - σ_m I`**, tracked via double contraction `J₂ = ½ s:s` (half the sum of squared entries of `s`) and von Mises stress `σ_vM = √(3 J₂)`.",
      callout: "Uniform pressure -p I slides Mohr's circle horizontally while leaving radius R and von Mises σ_vM invariant.",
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
      title: "Discretizing Beams Into Q4 Elements and 2×2 Gauss Points",
      body: "Next we switch from one point to a full cantilever beam. Real slender beams bend smoothly along the dashed **Timoshenko curve** (combining **Euler-Bernoulli** pure bending plus shear correction `κ = 5/6` with shear modulus `G`, area `A`, and moment `I`). Thin sheet stress uses **plane stress** (`σ_zz = 0`), whereas thick beams and walls enforce **plane strain** (`ε_zz = 0`, effective modulus `E' = E/(1 - ν²)`). Computers split the beam into straight-edged 4-node quads (`Q4`) evaluated at **`2×2` Gauss sample points**.",
      callout: "Straight-edged Q4 cells sampled at 2×2 Gauss points struggle to curve without inventing fake internal strain.",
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
      title: "Shear Locking (Slender L/t) vs Volumetric Locking (ν → 0.5)",
      body: "Two distinct **numerical Q4 locking artifacts** freeze the red `2×2` mesh far stiffer than reality. First, **shear locking**: as beam slenderness `L/t` grows even at ordinary steel `ν = 0.30`, straight-edged Q4 cells generate fake transverse shear `γ_xy` at off-center Gauss points. Second, **volumetric locking**: as Poisson's ratio `ν` (sideways bulge ratio) nears `0.5` like rubber, Lamé modulus `λ = Eν/((1+ν)(1-2ν))` shoots toward infinity and four divergence checks per cell lock bending rigid.",
      callout: "Shear locking strikes slender beams at normal ν = 0.30; volumetric locking strikes near-incompressible materials as ν → 0.5.",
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
      body: "Simply evaluating every energy term at 1 center point unlocks bending, yet allows floppy **hourglass modes** (unrealistic bowtie zigzags that have zero strain right at a cell's center!). **Selective Reduced Integration (`SRI` / `B-bar`)** splits stiffness `D = D_dev + D_vol + D_shear` using an element-averaged volumetric/shear matrix `B̄`: shape-distorting bending `D_dev` stays on `2×2` Gauss points for full rank stability, while `D_vol + D_shear` evaluate at 1 center point. Even at `ν = 0.495`, the green `SRI` beam tracks exact bending.",
      callout: "Green SRI lifts artificial locking constraints while 2×2 deviatoric sampling blocks floppy hourglass bowtie modes.",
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
      body: "We begin our stress-analysis arc by slicing a loaded steel block at any angle. On an oblique cut plane, the Cauchy traction vector `t = σ n` splits into a blue normal push `σ_n` straight across the cut and an orange shear `τ_n` sliding along it. Rotate the purple `θ` handle around the block until the orange shear arrow disappears, revealing the dashed principal stress axis `θ_p`.",
      tryPrompt:
        "Drag the **θ** handle around the element until shear traction drops to |τ_n| ≤ 3.0 MPa.",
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
        prompt: "Rotate the cut plane to a principal direction where |τ_n| ≤ 3.0 MPa",
        check: (sim, params) => Math.abs(evalMohr(sim, params).tauN) <= 3.0,
        progressText: (sim, params) => {
          const m = evalMohr(sim, params);
          return `θ = ${sim.thetaDeg.toFixed(1)}° (2θ = ${(2 * sim.thetaDeg).toFixed(0)}°) · |τ_n| = ${Math.abs(m.tauN).toFixed(1)} MPa`;
        },
        insight:
          "Because Cauchy traction transforms with cos(2θ) and sin(2θ), rotating the cut by 90° sweeps 180° across Mohr's circle."
      },
      takeaway:
        "Rotating a physical cut plane by θ rotates its traction coordinates by 2θ onto principal planes where shear vanishes.",
      whyExplanation:
        "Rotating the cut plane until shear vanished proved that any two-dimensional stress state has a natural principal orientation carrying purely normal tension or compression. Structural engineers use these principal stresses to predict crack propagation and directional material failure independent of coordinate axes.",
      camera: { scale: 1.16, nx: 0.5, ny: 0.52 },
      formalization: {
        label: "Formalize Cauchy Traction & 2θ Mohr Circle",
        formula:
          "\\sigma_n(\\theta) = \\frac{\\sigma_{xx}+\\sigma_{yy}}{2} + \\frac{\\sigma_{xx}-\\sigma_{yy}}{2}\\cos 2\\theta + \\tau_{xy}\\sin 2\\theta, \\qquad \\tau_n(\\theta) = -\\frac{\\sigma_{xx}-\\sigma_{yy}}{2}\\sin 2\\theta + \\tau_{xy}\\cos 2\\theta",
        note: "Traction $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ maps onto a circle of center $C = \\frac{1}{2}(\\sigma_{xx}+\\sigma_{yy})$ and radius $R$ parameterized by $2\\theta$.",
        citations: ["hughes2000fem"]
      }
    },
    {
      id: "hydrostatic-invariance",
      title: "Hydrostatic Pressure vs von Mises J₂ Invariance",
      bridgePages: [
        {
          id: "bridge-mohr-to-hydro",
          kicker: "Concept Bridge",
          title: "Splitting All-Around Pressure From Shape-Distorting Shear",
          body: "Step 1 showed how rotating a slice swaps normal pull `σ_n` and sliding shear `τ_n`. Now Mohr's circle opens on the right (`+τ_n` downward so counterclockwise `θ` sweeps counterclockwise `2θ`). Split any stress tensor into hydrostatic mean pressure `σ_m I` (equal underwater squeeze) and deviatoric stress `s = σ - σ_m I` (directional distortion). Ductile yield depends solely on `s:s` (double contraction = sum of squared entries) via `J₂ = ½ s:s` and `σ_vM = √(3 J₂)`.",
          callout: "Adding external pressure -p I slides Mohr's circle left along σ_n while leaving its radius R and σ_vM constant.",
          presetPatch: { mode: "mohr", sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 40, nu: 0.3, slenderness: 12 },
          visibleLayers: ["cauchy", "mohr"],
          focusHandles: [],
          hudIndices: [4, 3],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Having seen traction vary with cut angle, we now open **Mohr's circle** on the right, plotting normal stress `σ_n` horizontally and shear stress `τ_n` vertically (with `+τ_n` pointing down so physical rotation `θ` matches `2θ` sweeps). Uniform **hydrostatic pressure `−p I`** squeezes equally on all faces and shifts `σ_n` left without distorting shape. Because yield risk depends only on the **deviatoric** invariant **`J₂ = ½ s:s`** (`s = σ − σ_m I`), **von Mises stress `σ_vM = √(3 J₂)`** stays completely flat. Raise **Hydrostatic Pressure `p` ≥ 80 MPa** to confirm.",
      tryPrompt:
        "Raise **Hydrostatic Pressure p** to ≥ 80 MPa (or drag the circle center left) and verify von Mises stress stays constant.",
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
        prompt: "Push Hydrostatic Pressure p ≥ 80 MPa and verify von Mises stress remains invariant",
        check: (_sim, params) => Number(params.hydrostaticP ?? 0) >= 80,
        progressText: (sim, params) => {
          const m = evalMohr(sim, params);
          return `p = ${Number(params.hydrostaticP ?? 0).toFixed(0)} / 80 MPa · σ_vM = ${m.vonMises.toFixed(1)} MPa (constant)`;
        },
        insight:
          "Adding -p I shifts mean stress σ_m without altering deviatoric stress s = σ - σ_m I, leaving J₂ and von Mises unchanged."
      },
      takeaway:
        "Hydrostatic pressure shifts Mohr's circle horizontally without altering its radius R or the deviatoric J₂ von Mises stress.",
      whyExplanation:
        "Increasing deep-water pressure slid Mohr's circle leftward while leaving its radius and von Mises stress completely unchanged. This proves that uniform squeezing cannot cause ductile metals to yield; only deviatoric shear differences drive plastic flow in solid mechanics.",
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 },
      formalization: {
        label: "Formalize Hydrostatic-Deviatoric J₂ Split",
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
          title: "From Point Stress Tensors to a 4×2 Q4 Cantilever Mesh",
          body: "Steps 1 and 2 analyzed stress at one point using plane stress (`σ_zz = 0` for thin plates). Now we discretize a full cantilever beam into a `4×2` mesh of bilinear 4-node quads (`Q4`) evaluated at `2×2` internal Gauss points under plane strain (`ε_zz = 0`, effective modulus `E' = E/(1 - ν²)`). The dashed analytical reference follows Timoshenko beam theory (Euler-Bernoulli bending plus transverse shear via `κ = 5/6`, shear modulus `G`, area `A`, and inertia `I`).",
          callout: "Watch how the red Full 2×2 Q4 mesh compares against the dashed Timoshenko bending curve as geometry slims down.",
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
          body: "Hold Poisson's ratio fixed at ordinary steel (`ν = 0.30`). Because straight-edged Q4 edges cannot curve into pure quadratic bending arcs, flexing a thin Q4 cell creates nonzero parasitic transverse shear `γ_xy` at its `2×2` Gauss points. As slenderness `L/t` rises past `30`, that fake shear stiffness dwarfs true bending compliance and freezes the red beam far stiffer than reality.",
          callout: "At fixed ν = 0.30, raising slenderness L/t triggers pure shear locking in standard 2×2 Q4 elements.",
          presetPatch: { mode: "locking", nu: 0.3, slenderness: 28, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
          visibleLayers: ["beam", "sweep"],
          focusHandles: [],
          hudIndices: [0, 2, 4],
          autoPlay: false,
          camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
        }
      ],
      body: "Moving from point stress to structural meshes at ordinary steel Poisson's ratio (`ν = 0.30`), we test **shear locking** directly. Straight-edged bilinear `Q4` elements cannot curve cleanly, so `2×2` Gauss quadrature invents parasitic transverse shear `γ_xy` as the beam gets thinner. Drag the beam handle or raise slenderness `L/t ≥ 36` and watch the red `2×2` Q4 deflection collapse far below the dashed Timoshenko curve.",
      tryPrompt:
        "Raise **Beam Slenderness L/t** to ≥ 36 (at fixed ν = 0.30) to watch **Full 2×2 Q4** collapse into shear locking.",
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
        prompt: "Increase Beam Slenderness L/t ≥ 36 at ν = 0.30 to expose Q4 shear locking",
        check: (_sim, params) => Number(params.slenderness ?? 8) >= 36,
        progressText: (_sim, params) => {
          const q4 = evalCantilever(params);
          return `L/t = ${Number(params.slenderness ?? 8).toFixed(0)} / 36 · ν = ${Number(params.nu ?? 0.3).toFixed(2)} · Full Q4 = ${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}% exact`;
        },
        insight:
          "As L/t grows at fixed ν = 0.30, parasitic shear γ_xy at the 2×2 Gauss points locks the red Q4 beam far below exact Timoshenko bending."
      },
      takeaway:
        "Full 2×2 quadrature on bilinear Q4 elements suffers severe shear locking in slender beams even at ordinary ν = 0.30.",
      whyExplanation:
        "Making the beam slender at normal steel ν = 0.30 collapsed standard 2×2 Q4 bending to a tiny fraction of exact Timoshenko deflection because straight element edges invent parasitic shear strain. Left uncorrected, shear locking ruins stiffness predictions on thin plates and beams.",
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
          body: "Step 3 exposed **shear locking** from high slenderness `L/t` at `ν = 0.30`. Now hold `L/t = 30` and approach rubber-like **incompressibility** (`ν → 0.5`), where Lamé modulus `λ = Eν/((1+ν)(1-2ν)) → ∞` enforces zero volume change at all four `2×2` Gauss points (**volumetric locking**). Simply dropping everything to 1 center point causes floppy **hourglass bowtie modes** (zero-energy zigzags invisible at the centroid). The green **`SRI / B-bar`** mesh averages volumetric and shear strains at 1 center point (`B̄`) while keeping `2×2` integration on deviatoric bending `D_dev`.",
          callout: "Green SRI / B-bar lifts both shear and volumetric locking while 2×2 deviatoric sampling prevents hourglass wobbles.",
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
      body: "Now we add the green **Selective Reduced Integration (`SRI / B-bar`)** beam and test **volumetric locking**. As **Poisson's ratio `ν`** (sideways bulge per axial stretch) nears incompressible rubber (`ν → 0.5`), the **Lamé constant `λ = Eν / ((1 + ν)(1 − 2ν))`** diverges toward `∞`, turning all four `2×2` Gauss-point divergence checks into rigid locks inside the red `Q4` mesh. Green `SRI / B-bar` evaluates pressure and shear at `1` center point to unlock bending while keeping `2×2` deviatoric bending to prevent floppy hourglass modes. Push **`ν ≥ 0.490`**, then answer the check.",
      tryPrompt:
        "Push **Poisson's Ratio ν** to ≥ 0.490 (slider or sweep handle) to compare green **SRI / B-bar** against locked red **Full 2×2 Q4**, then answer the Concept Check.",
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
        prompt: "Push Poisson's ratio ν ≥ 0.490 to expose volumetric locking vs green SRI / B-bar",
        check: (_sim, params) => Number(params.nu ?? 0.3) >= 0.49,
        progressText: (_sim, params) => {
          const q4 = evalCantilever(params);
          return `ν = ${Number(params.nu ?? 0.3).toFixed(3)} / 0.490 · Full Q4 = ${(q4.fullQ4.normalizedDeflection * 100).toFixed(1)}% · SRI = ${(q4.sriQ4.normalizedDeflection * 100).toFixed(1)}%`;
        },
        insight:
          "As ν → 0.5, diverging λ locks all four 2×2 Gauss points, whereas 1-point volumetric/shear SRI restores near-100% bending."
      },
      microCheck: {
        question:
          "Why does Selective Reduced Integration (SRI / B-bar) eliminate Q4 locking near ν = 0.499 without introducing hourglass zero-energy modes?",
        options: [
          "It replaces all 4-node elements with rigid triangles",
          "It integrates volumetric and shear strain at 1 center Gauss point while keeping 2×2 integration on deviatoric bending",
          "It sets Poisson's ratio to zero inside the stiffness matrix",
          "It drops all bending terms from the variational energy"
        ],
        correctIndex: 1,
        hint: "Think about the split D = D_dev^(2×2) + D_vol^(1×1) + D_shear^(1×1): which part prevents hourglassing and which part lifts the over-constraint?",
        explanation:
          "Evaluating volumetric and transverse shear at the single element centroid drops spurious constraints from 4 to 1 per element, while full 2×2 deviatoric integration preserves rank stability against hourglassing."
      },
      takeaway:
        "Selective Reduced Integration (SRI / B-bar) cures both shear and volumetric Q4 locking while maintaining full deviatoric rank stability.",
      whyExplanation:
        "Pushing ν toward 0.5 froze the red 2×2 beam while the green SRI mesh tracked exact bending, showing how evaluating volumetric and shear terms at the element center removes spurious over-constraints without triggering floppy hourglass modes. Structural FEA solvers rely on SRI or B-bar formulations to model thin shells, rubber seals, and elastomers accurately.",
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
      title: "The 2-Theta Factor on Mohr's Circle",
      question:
        "If you rotate an imaginary cut plane inside a stressed 2D block by 45 degrees physically, by how many degrees does its state point move around Mohr's circle?",
      options: [
        "45 degrees, matching physical rotation one-to-one.",
        "22.5 degrees, because shear halves the angle.",
        "90 degrees, because Cauchy traction transforms with cos(2θ) and sin(2θ).",
        "180 degrees, landing immediately back on the same principal plane."
      ],
      correctIndex: 2,
      hint: "Look inside the trigonometric functions of σ_n(θ) and τ_n(θ).",
      explanation:
        "Because stress transforms as a second-order tensor, physical rotation θ maps to angle 2θ around Mohr's circle; thus 45° physically sweeps 90° on the circle.",
      presetPatch: { mode: "mohr", sigmaXx: 75, sigmaYy: 15, tauXy: 35, hydrostaticP: 0, nu: 0.3, slenderness: 12 },
      visibleLayers: ["cauchy", "mohr"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q2",
      kicker: "Concept Check",
      title: "Principal Planes and Zero Shear",
      question:
        "What defines a principal stress direction on Mohr's circle?",
      options: [
        "The two points where the circle crosses the horizontal axis, meaning shear traction τ_n = 0.",
        "The topmost point where shear τ_n hits its maximum possible radius R.",
        "The origin (0, 0) where both normal and shear stress vanish.",
        "Any slice oriented exactly at 0 degrees to the global x-axis."
      ],
      correctIndex: 0,
      hint: "Check the vertical coordinate τ_n when σ_n reaches its maximum or minimum value.",
      explanation:
        "At the left and right edges of Mohr's circle (τ_n = 0), the cut plane carries pure normal tension or compression with zero sliding shear.",
      presetPatch: { mode: "mohr", sigmaXx: 75, sigmaYy: 15, tauXy: 35, hydrostaticP: 0, nu: 0.3, slenderness: 12 },
      visibleLayers: ["cauchy", "mohr"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q3",
      kicker: "Concept Check",
      title: "Why Uniform Pressure Does Not Yield Ductile Metals",
      question:
        "A steel part is lowered deep into the ocean, adding +100 MPa of uniform external hydrostatic pressure (-p I). What happens to Mohr's circle radius R and von Mises stress σ_vM?",
      options: [
        "Both R and σ_vM grow by +100 MPa proportionally.",
        "Mohr's circle shrinks to a single point at zero shear.",
        "σ_vM doubles while Mohr's circle stays stationary.",
        "Mohr's circle translates left along the σ_n axis while both R and σ_vM stay unchanged."
      ],
      correctIndex: 3,
      hint: "Check whether -p I enters the deviatoric stress difference s = σ - σ_m I.",
      explanation:
        "Uniform pressure shifts every normal component equally, canceling completely from deviatoric stress s, J_2, circle radius R, and von Mises yield risk.",
      presetPatch: { mode: "mohr", sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 90, nu: 0.3, slenderness: 12 },
      visibleLayers: ["cauchy", "mohr"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q4",
      kicker: "Concept Check",
      title: "Why Near-Incompressibility Locks Full 2x2 Q4 Elements",
      question:
        "As Poisson's ratio ν approaches 0.5 inside a standard full 2x2 Gauss-integrated Q4 beam mesh, why does the beam freeze far stiffer than exact physics?",
      options: [
        "Young's modulus E drops to zero near ν = 0.5.",
        "Lamé parameter λ diverges as ν -> 0.5, turning all 4 Gauss-point divergence checks into harsh over-constraints that lock bending.",
        "Bilinear elements flip their node order clockwise when compressed.",
        "Transverse load P cancels itself symmetrically across the midplane."
      ],
      correctIndex: 1,
      hint: "Inspect the denominator (1 - 2ν) in λ = Eν / ((1+ν)(1-2ν)).",
      explanation:
        "Near incompressibility (1 - 2ν -> 0), enforcing zero volume change at all four 2x2 Gauss points leaves too few bending degrees of freedom, locking the beam rigid.",
      presetPatch: { mode: "locking", nu: 0.495, slenderness: 32, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
      visibleLayers: ["beam", "sweep"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    },
    {
      id: "lab34-q5",
      kicker: "Concept Check",
      title: "Avoiding Hourglassing While Curing Locking",
      question:
        "If reducing volumetric and shear integration to 1 center Gauss point cures Q4 locking, why does SRI NOT also drop deviatoric bending to 1 point?",
      options: [
        "Because 1-point bending multiplies element stiffness by 16x.",
        "Because deviatoric bending terms vanish whenever ν > 0.3.",
        "Because 1-point full integration leaves zero-energy hourglass wobbles; keeping 2x2 on deviatoric bending preserves full rank stability.",
        "Because Gauss centroids cannot compute normal stress σ_xx."
      ],
      correctIndex: 2,
      hint: "Recall what happens to a quadrilateral mesh if an entire element is evaluated at only one central point.",
      explanation:
        "Splitting D_dev (2x2) from D_vol + D_shear (1x1) relaxes parasitic constraints without sacrificing rank stability against spurious hourglass modes.",
      presetPatch: { mode: "locking", nu: 0.499, slenderness: 30, sigmaXx: 80, sigmaYy: 20, tauXy: 35, hydrostaticP: 0 },
      visibleLayers: ["beam", "sweep", "sriMesh"],
      camera: { scale: 1.0, nx: 0.5, ny: 0.5 }
    }
  ],
  diveDeeper: [
    {
      id: "dd-cauchy-mohr",
      title: "Cauchy Stress & Mohr's Circle Transformation",
      category: "theory",
      markdown:
        "Rotating an internal cut plane by $\\theta$ maps the traction vector $\\mathbf{t} = \\boldsymbol{\\sigma}\\mathbf{n}$ onto normal and tangential coordinates $(\\sigma_n, \\tau_n)$ around a circle of center $C = \\frac{1}{2}(\\sigma_{xx}+\\sigma_{yy})$ and radius $R$. Adding $-p\\mathbf{I}_3$ shifts the circle horizontally without altering $R$ or $J_2$ [@simo1998].",
      formula:
        "\\sigma_n(\\theta) = \\frac{\\sigma_{xx}+\\sigma_{yy}}{2} + \\frac{\\sigma_{xx}-\\sigma_{yy}}{2}\\cos 2\\theta + \\tau_{xy}\\sin 2\\theta, \\qquad \\sigma_{\\text{vM}} = \\sqrt{3 J_2}",
      citations: ["simo1998"]
    },
    {
      id: "dd-q4-locking",
      title: "Parasitic Shear & Volumetric Locking in Q4",
      category: "theory",
      markdown:
        "Bilinear Q4 shape functions cannot represent quadratic bending curvature without generating nonzero $\\gamma_{xy}$ at $2\\times 2$ Gauss points, nor can they satisfy four point-wise $\\varepsilon_{xx}+\\varepsilon_{yy}=0$ constraints per element as $\\nu\\to 0.5$ without locking [@hughes2000fem].",
      formula:
        "\\delta_{\\text{Timoshenko}} = \\frac{P L^3}{3 E' I} + \\frac{P L}{\\kappa G A}, \\qquad E' = \\frac{E}{1-\\nu^2}",
      citations: ["hughes2000fem"]
    },
    {
      id: "dd-bbar-sri",
      title: "Selective Reduced Integration (SRI / B-bar)",
      category: "architecture",
      markdown:
        "Splitting $\\mathbf{D} = \\mathbf{D}_{\\text{dev}}^{(2\\times 2)} + \\mathbf{D}_{\\text{vol}}^{(1\\times 1)} + \\mathbf{D}_{\\text{shear}}^{(1\\times 1)}$ removes both locking mechanisms with zero hourglass modes [@hughes2000fem], keeping explicit/implicit structural solvers accurate up to near-incompressible elastomers and crash foam [@acary2008].",
      formula:
        "\\mathbf{K}_{\\text{SRI}} = \\sum_{g=1}^{4} w_g \\mathbf{B}_g^T \\mathbf{D}_{\\text{dev}} \\mathbf{B}_g J_g + 4 \\mathbf{B}_0^T (\\mathbf{D}_{\\text{vol}} + \\mathbf{D}_{\\text{shear}}) \\mathbf{B}_0 J_0",
      citations: ["hughes2000fem", "acary2008"]
    }
  ]
};
