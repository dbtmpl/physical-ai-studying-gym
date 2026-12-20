/**
 * Pure solid mechanics, structural stability, and contact time-integration solvers
 * for Pillar 3 extended labs (3.4, 3.5, 3.6):
 *   - Lab 3.4: Cauchy stress tensor, Mohr's circle, J2/von Mises hydrostatic invariance,
 *              and 2D Q4 finite-element cantilever beam solver (Full 2x2 vs SRI/B-bar vs Timoshenko).
 *   - Lab 3.5: Thin-shell membrane vs bending rigidity, Euler/Southwell imperfect column buckling,
 *              and Wierzbicki-Abramowicz square crush-can super-folding mechanics.
 *   - Lab 3.6: 1D elastic wave chain integrators (Central Difference, Backward Euler, Newmark-beta),
 *              4-bar closed kinematic linkage projection (Uncorrected, Baumgarte, P-ADMM),
 *              and 4-block vertical contact stack solvers (Penalty, PGS, XPBD, MuJoCo Dual, IPC Log-Barrier).
 */

// ============================================================================
// Deterministic Seeded PRNG
// ============================================================================

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================================
// Lab 3.4A: Cauchy Stress Tensor, Mohr's Circle & Hydrostatic Decomposition
// ============================================================================

export interface MohrStressInput {
  /** Base normal stress sigma_xx (MPa). */
  sigmaXx: number;
  /** Base normal stress sigma_yy (MPa). */
  sigmaYy: number;
  /** Base shear stress tau_xy (MPa). */
  tauXy: number;
  /** Cut-plane outward normal angle theta in degrees (CCW from +x). */
  thetaDeg: number;
  /** Superimposed deep-ocean hydrostatic pressure p >= 0 (adds -p*I_3, MPa). */
  hydrostaticP?: number;
  /** Out-of-plane assumption: 'plane_stress' (default, base szz=0) or 'plane_strain'. */
  mode?: "plane_stress" | "plane_strain";
  /** Poisson's ratio used when mode === 'plane_strain' (default 0.3). */
  nu?: number;
}

export interface MohrCircleResult {
  /** Effective in-plane stresses after applying -p*I. */
  sigmaXxEff: number;
  sigmaYyEff: number;
  sigmaZzEff: number;
  tauXyEff: number;
  /** Cut-plane normal and shear stresses on plane with normal n(theta). */
  sigmaN: number;
  tauN: number;
  /** Traction vector t = sigma * n on the cut plane (MPa). */
  traction: [number, number];
  /** Outward unit normal n and tangent m of the cut plane. */
  normal: [number, number];
  tangent: [number, number];
  /** Mohr's circle center C and radius R = tau_max_in_plane. */
  center: number;
  radius: number;
  /** In-plane principal stresses sigma_1 >= sigma_2. */
  sigma1: number;
  sigma2: number;
  /** Principal stress orientation angle in degrees (in [-90, 90]). */
  thetaPrincipalDeg: number;
  /** 2D stress invariants I1 = tr(sigma_2D), I2 = det(sigma_2D). */
  I1_2d: number;
  I2_2d: number;
  /** 3D hydrostatic mean stress sigma_m = tr(sigma)/3 (MPa). */
  sigmaMean: number;
  /** 3D deviatoric tensor components s_ij = sigma_ij - sigma_m * delta_ij. */
  deviatoric: {
    sxx: number;
    syy: number;
    szz: number;
    sxy: number;
  };
  /** Second deviatoric invariant J2 (MPa^2) and von Mises equivalent stress (MPa). */
  J2: number;
  vonMises: number;
}

/**
 * Evaluate the 2D Cauchy stress transformation, Mohr's circle geometry, traction vector,
 * and 3D hydrostatic-deviatoric split (sigma_m, J2, von Mises) under optional hydrostatic pressure p.
 */
export function computeMohrCircle(input: MohrStressInput): MohrCircleResult {
  const p = input.hydrostaticP ?? 0;
  const nu = input.nu ?? 0.3;
  const baseSzz =
    input.mode === "plane_strain" ? nu * (input.sigmaXx + input.sigmaYy) : 0;

  // Apply uniform 3D hydrostatic pressure -p * I_3
  const sx = input.sigmaXx - p;
  const sy = input.sigmaYy - p;
  const sz = baseSzz - p;
  const txy = input.tauXy;

  const theta = (input.thetaDeg * Math.PI) / 180;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const c2 = Math.cos(2 * theta);
  const s2 = Math.sin(2 * theta);

  // Traction vector t = sigma * n, with n = (cos theta, sin theta), m = (-sin theta, cos theta)
  const tx = sx * c + txy * s;
  const ty = txy * c + sy * s;

  const sigmaN = 0.5 * (sx + sy) + 0.5 * (sx - sy) * c2 + txy * s2;
  const tauN = -0.5 * (sx - sy) * s2 + txy * c2;

  const center = 0.5 * (sx + sy);
  const halfDiff = 0.5 * (sx - sy);
  const radius = Math.hypot(halfDiff, txy);
  const sigma1 = center + radius;
  const sigma2 = center - radius;
  const thetaPrincipalDeg = (0.5 * Math.atan2(txy, halfDiff) * 180) / Math.PI;

  // 3D hydrostatic / deviatoric decomposition
  const sigmaMean = (sx + sy + sz) / 3;
  const sxx = sx - sigmaMean;
  const syy = sy - sigmaMean;
  const szz = sz - sigmaMean;
  const sxy = txy;

  const J2 = 0.5 * (sxx * sxx + syy * syy + szz * szz) + sxy * sxy;
  const vonMises = Math.sqrt(Math.max(0, 3 * J2));

  return {
    sigmaXxEff: sx,
    sigmaYyEff: sy,
    sigmaZzEff: sz,
    tauXyEff: txy,
    sigmaN,
    tauN,
    traction: [tx, ty],
    normal: [c, s],
    tangent: [-s, c],
    center,
    radius,
    sigma1,
    sigma2,
    thetaPrincipalDeg,
    I1_2d: sx + sy,
    I2_2d: sx * sy - txy * txy,
    sigmaMean,
    deviatoric: { sxx, syy, szz, sxy },
    J2,
    vonMises
  };
}

// ============================================================================
// Lab 3.4B: 2D Plane-Strain Q4 Cantilever Beam FEM (Full 2x2 vs SRI / B-bar)
// ============================================================================

export interface CantileverQ4Input {
  /** Beam length L (mm or dimensionless). */
  length: number;
  /** Beam thickness / height h (same length unit as length). */
  thickness: number;
  /** Young's modulus E (MPa). */
  youngModulus: number;
  /** Poisson's ratio nu in [0, 0.4995]. */
  nu: number;
  /** Downward tip shear force P (N per unit out-of-plane width). */
  tipLoad: number;
  /** Axial Q4 segments (default 4). */
  nx?: number;
  /** Through-thickness Q4 layers (default 2 so Poisson anticlastic bending resolves cleanly). */
  ny?: number;
}

export interface Q4FieldResult {
  /** Downward tip deflection delta (> 0 downward). */
  tipDeflection: number;
  /** Ratio delta_fem / delta_analytical (1.0 = exact, << 1.0 = locked). */
  normalizedDeflection: number;
  /** Deformed nodal coordinates [(x, y), ...] matching refNodes ordering. */
  deformedNodes: [number, number][];
  /** Per-element von Mises stress estimate at element center. */
  elementVonMises: number[];
}

export interface CantileverQ4Result {
  nx: number;
  ny: number;
  /** Reference undeformed nodal coordinates [(x, y), ...]. */
  refNodes: [number, number][];
  /** Element connectivity [n0, n1, n2, n3] (CCW). */
  elements: [number, number, number, number][];
  /** Exact analytical Timoshenko plane-strain tip deflection delta = PL^3/(3E'I) + PL/(kappa*G*A). */
  analyticalTipDeflection: number;
  /** Pure Euler-Bernoulli component PL^3/(3E'I). */
  eulerBernoulliDeflection: number;
  /** Transverse shear component PL/(kappa*G*A). */
  shearDeflection: number;
  /** Full 2x2 Gauss quadrature Q4 solution (exhibits shear + volumetric locking). */
  fullQ4: Q4FieldResult;
  /** Selective Reduced Integration (SRI / B-bar) Q4 solution (locking-free). */
  sriQ4: Q4FieldResult;
  /** Stiffness inflation factor delta_sri / delta_full (>> 1 when locked). */
  lockingStiffnessRatio: number;
}

function solveDenseLinearSystem(AIn: number[][], bIn: number[]): number[] {
  const n = bIn.length;
  const A = AIn.map((row) => row.slice());
  const b = bIn.slice();

  for (let i = 0; i < n; i++) {
    let piv = i;
    let maxVal = Math.abs(A[i][i]);
    for (let r = i + 1; r < n; r++) {
      const v = Math.abs(A[r][i]);
      if (v > maxVal) {
        maxVal = v;
        piv = r;
      }
    }
    if (piv !== i) {
      [A[i], A[piv]] = [A[piv], A[i]];
      [b[i], b[piv]] = [b[piv], b[i]];
    }
    const diag = Math.abs(A[i][i]) < 1e-18 ? 1e-18 : A[i][i];
    for (let r = i + 1; r < n; r++) {
      const factor = A[r][i] / diag;
      if (factor === 0) continue;
      for (let c = i; c < n; c++) {
        A[r][c] -= factor * A[i][c];
      }
      b[r] -= factor * b[i];
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = b[i];
    for (let c = i + 1; c < n; c++) {
      sum -= A[i][c] * x[c];
    }
    const diag = Math.abs(A[i][i]) < 1e-18 ? 1e-18 : A[i][i];
    x[i] = sum / diag;
  }
  return x;
}

function assembleAndSolveQ4(
  nx: number,
  ny: number,
  L: number,
  h: number,
  E: number,
  nu: number,
  P: number,
  scheme: "full" | "sri",
  refNodes: [number, number][],
  elements: [number, number, number, number][],
  deltaAna: number
): Q4FieldResult {
  const nNodes = refNodes.length;
  const nDof = nNodes * 2;
  const K: number[][] = Array.from({ length: nDof }, () =>
    new Array<number>(nDof).fill(0)
  );
  const f = new Array<number>(nDof).fill(0);

  // Plane-strain Lame parameters
  const nuSafe = Math.min(0.4995, Math.max(0, nu));
  const lam = (E * nuSafe) / ((1 + nuSafe) * (1 - 2 * nuSafe));
  const mu = E / (2 * (1 + nuSafe));
  const K3d = lam + (2 / 3) * mu;

  const Dfull: readonly [readonly number[], readonly number[], readonly number[]] = [
    [lam + 2 * mu, lam, 0],
    [lam, lam + 2 * mu, 0],
    [0, 0, mu]
  ];
  const Ddev: readonly [readonly number[], readonly number[], readonly number[]] = [
    [(4 / 3) * mu, (-2 / 3) * mu, 0],
    [(-2 / 3) * mu, (4 / 3) * mu, 0],
    [0, 0, 0]
  ];
  const Dvol: readonly [readonly number[], readonly number[], readonly number[]] = [
    [K3d, K3d, 0],
    [K3d, K3d, 0],
    [0, 0, 0]
  ];
  const Dshear: readonly [readonly number[], readonly number[], readonly number[]] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, mu]
  ];

  const dx = L / nx;
  const dy = h / ny;
  const detJ = (dx * dy) / 4;
  const invJx = 2 / dx;
  const invJy = 2 / dy;

  const buildB = (xi: number, eta: number): number[][] => {
    const dNdxi = [
      -0.25 * (1 - eta),
      0.25 * (1 - eta),
      0.25 * (1 + eta),
      -0.25 * (1 + eta)
    ];
    const dNdeta = [
      -0.25 * (1 - xi),
      -0.25 * (1 + xi),
      0.25 * (1 + xi),
      0.25 * (1 - xi)
    ];
    const B: number[][] = [
      new Array<number>(8).fill(0),
      new Array<number>(8).fill(0),
      new Array<number>(8).fill(0)
    ];
    for (let a = 0; a < 4; a++) {
      const dNdx = dNdxi[a] * invJx;
      const dNdy = dNdeta[a] * invJy;
      B[0][2 * a] = dNdx;
      B[1][2 * a + 1] = dNdy;
      B[2][2 * a] = dNdy;
      B[2][2 * a + 1] = dNdx;
    }
    return B;
  };

  const accumulateGauss = (
    Ke: number[][],
    xi: number,
    eta: number,
    weight: number,
    D: readonly [readonly number[], readonly number[], readonly number[]]
  ) => {
    const B = buildB(xi, eta);
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) {
        let s = 0;
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            s += B[r][i] * D[r][c] * B[c][j];
          }
        }
        Ke[i][j] += s * weight * detJ;
      }
    }
  };

  const gp = 1 / Math.sqrt(3);

  for (const nids of elements) {
    const Ke: number[][] = Array.from({ length: 8 }, () =>
      new Array<number>(8).fill(0)
    );
    if (scheme === "full") {
      for (const xi of [-gp, gp]) {
        for (const eta of [-gp, gp]) {
          accumulateGauss(Ke, xi, eta, 1, Dfull);
        }
      }
    } else {
      // SRI / B-bar: 2x2 deviatoric normal + 1-pt volumetric + 1-pt transverse shear
      for (const xi of [-gp, gp]) {
        for (const eta of [-gp, gp]) {
          accumulateGauss(Ke, xi, eta, 1, Ddev);
        }
      }
      accumulateGauss(Ke, 0, 0, 4, Dvol);
      accumulateGauss(Ke, 0, 0, 4, Dshear);
    }

    for (let a = 0; a < 4; a++) {
      for (let b = 0; b < 4; b++) {
        for (let p = 0; p < 2; p++) {
          for (let q = 0; q < 2; q++) {
            K[nids[a] * 2 + p][nids[b] * 2 + q] += Ke[2 * a + p][2 * b + q];
          }
        }
      }
    }
  }

  // Consistent traction weights on right edge (x = L)
  for (let j = 0; j <= ny; j++) {
    const nid = j * (nx + 1) + nx;
    const w = ny === 1 ? 0.5 : j === 0 || j === ny ? 0.5 / ny : 1 / ny;
    f[nid * 2 + 1] -= P * w;
  }

  // Clamp left edge (x = 0)
  const fixed = new Set<number>();
  for (let j = 0; j <= ny; j++) {
    const nid = j * (nx + 1);
    fixed.add(nid * 2);
    fixed.add(nid * 2 + 1);
  }

  const free: number[] = [];
  for (let d = 0; d < nDof; d++) {
    if (!fixed.has(d)) free.push(d);
  }

  const Kff = free.map((i) => free.map((j) => K[i][j]));
  const ff = free.map((i) => f[i]);
  const uFree = solveDenseLinearSystem(Kff, ff);

  const u = new Array<number>(nDof).fill(0);
  free.forEach((d, idx) => {
    u[d] = uFree[idx];
  });

  // Average downward tip deflection at x = L
  let tipV = 0;
  for (let j = 0; j <= ny; j++) {
    const nid = j * (nx + 1) + nx;
    tipV += u[nid * 2 + 1];
  }
  tipV /= ny + 1;
  const tipDeflection = -tipV;

  const deformedNodes: [number, number][] = refNodes.map(([rx, ry], nid) => [
    rx + u[nid * 2],
    ry + u[nid * 2 + 1]
  ]);

  // Element-center von Mises stress
  const B0 = buildB(0, 0);
  const elementVonMises: number[] = elements.map((nids) => {
    const ue = new Array<number>(8);
    for (let a = 0; a < 4; a++) {
      ue[2 * a] = u[nids[a] * 2];
      ue[2 * a + 1] = u[nids[a] * 2 + 1];
    }
    const eps = [0, 0, 0];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 8; c++) {
        eps[r] += B0[r][c] * ue[c];
      }
    }
    const sigX = (lam + 2 * mu) * eps[0] + lam * eps[1];
    const sigY = lam * eps[0] + (lam + 2 * mu) * eps[1];
    const sigZ = lam * (eps[0] + eps[1]);
    const tau = mu * eps[2];
    const j2 =
      ((sigX - sigY) ** 2 + (sigY - sigZ) ** 2 + (sigZ - sigX) ** 2) / 6 +
      tau * tau;
    return Math.sqrt(Math.max(0, 3 * j2));
  });

  return {
    tipDeflection,
    normalizedDeflection: deltaAna > 0 ? tipDeflection / deltaAna : 1,
    deformedNodes,
    elementVonMises
  };
}

/**
 * Genuine 2D plane-strain Q4 cantilever beam FEM solver comparing Full 2x2 Gauss
 * quadrature against Selective Reduced Integration (SRI / B-bar) and analytical
 * Timoshenko beam theory delta = P*L^3/(3*E'*I) + P*L/(kappa*G*A).
 */
export function solveCantileverQ4(input: CantileverQ4Input): CantileverQ4Result {
  const nx = input.nx ?? 4;
  const ny = input.ny ?? 2;
  const L = Math.max(1e-3, input.length);
  const h = Math.max(1e-4, input.thickness);
  const E = Math.max(1, input.youngModulus);
  const nu = Math.min(0.4995, Math.max(0, input.nu));
  const P = input.tipLoad;

  const refNodes: [number, number][] = [];
  for (let j = 0; j <= ny; j++) {
    const y = -h * 0.5 + (j / ny) * h;
    for (let i = 0; i <= nx; i++) {
      const x = (i / nx) * L;
      refNodes.push([x, y]);
    }
  }

  const elements: [number, number, number, number][] = [];
  for (let ey = 0; ey < ny; ey++) {
    for (let ex = 0; ex < nx; ex++) {
      const n0 = ey * (nx + 1) + ex;
      const n1 = n0 + 1;
      const n2 = (ey + 1) * (nx + 1) + ex + 1;
      const n3 = (ey + 1) * (nx + 1) + ex;
      elements.push([n0, n1, n2, n3]);
    }
  }

  // Analytical plane-strain Timoshenko cantilever deflection
  const Ep = E / (1 - nu * nu);
  const I = (h * h * h) / 12;
  const G = E / (2 * (1 + nu));
  const kappa = 5 / 6;
  const eulerBernoulliDeflection = (P * L * L * L) / (3 * Ep * I);
  const shearDeflection = (P * L) / (kappa * G * h);
  const analyticalTipDeflection = eulerBernoulliDeflection + shearDeflection;

  const fullQ4 = assembleAndSolveQ4(
    nx,
    ny,
    L,
    h,
    E,
    nu,
    P,
    "full",
    refNodes,
    elements,
    analyticalTipDeflection
  );
  const sriQ4 = assembleAndSolveQ4(
    nx,
    ny,
    L,
    h,
    E,
    nu,
    P,
    "sri",
    refNodes,
    elements,
    analyticalTipDeflection
  );

  const lockingStiffnessRatio =
    Math.abs(fullQ4.tipDeflection) > 1e-12
      ? sriQ4.tipDeflection / fullQ4.tipDeflection
      : 1e6;

  return {
    nx,
    ny,
    refNodes,
    elements,
    analyticalTipDeflection,
    eulerBernoulliDeflection,
    shearDeflection,
    fullQ4,
    sriQ4,
    lockingStiffnessRatio
  };
}

// ============================================================================
// Lab 3.5: Thin-Shell Rigidity, Euler-Southwell Buckling & Wierzbicki Crush
// ============================================================================

export interface ShellBucklingInput {
  /** Young's modulus E (MPa). */
  youngModulus: number;
  /** Poisson's ratio nu. */
  nu: number;
  /** Wall thickness t (mm). */
  thicknessMm: number;
  /** Column / panel width b (mm). */
  widthMm: number;
  /** Column length L (mm). */
  lengthMm: number;
  /** Initial mid-span geometric imperfection e_0 (mm). */
  imperfectionMm: number;
  /** Applied axial compressive load P (kN). */
  axialLoadKn: number;
}

export interface ShellBucklingResult {
  /** Membrane in-plane rigidity C = E*t / (1 - nu^2) (N/mm). */
  membraneRigidityC: number;
  /** Bending flexural rigidity D = E*t^3 / (12*(1 - nu^2)) (N*mm). */
  bendingRigidityD: number;
  /** Rigidity ratio D / C = t^2 / 12 (mm^2). */
  rigidityRatioDoverC: number;
  /** Euler critical buckling load P_cr = pi^2 * E * I / L^2 (kN). */
  eulerPcrKn: number;
  /** Load ratio P / P_cr. */
  loadRatio: number;
  /** Additional Southwell lateral deflection w(P) = e_0 / (P_cr/P - 1) (mm). */
  southwellDeflectionMm: number;
  /** Total mid-span eccentricity e_0 + w(P) (mm). */
  totalDeflectionMm: number;
  /** True if P >= P_cr (buckled / post-critical). */
  buckled: boolean;
  /** Sampled Southwell bifurcation curve [(P_kN, w_mm), ...]. */
  curve: { pKn: number; wMm: number }[];
}

/**
 * Compute thin-shell membrane (t) vs bending (t^3) rigidities and exact
 * Euler-Southwell imperfect column bifurcation curve w(P) = e_0 / (P_cr/P - 1).
 */
export function computeShellBuckling(input: ShellBucklingInput): ShellBucklingResult {
  const E = Math.max(1, input.youngModulus); // MPa = N/mm^2
  const nu = Math.min(0.49, Math.max(0, input.nu));
  const t = Math.max(0.1, input.thicknessMm);
  const b = Math.max(5, input.widthMm);
  const L = Math.max(20, input.lengthMm);
  const e0 = Math.max(0, input.imperfectionMm);
  const P = Math.max(0, input.axialLoadKn);

  const denom = 1 - nu * nu;
  const membraneRigidityC = (E * t) / denom;
  const bendingRigidityD = (E * t * t * t) / (12 * denom);
  const rigidityRatioDoverC = bendingRigidityD / membraneRigidityC;

  // Second moment of area I = b * t^3 / 12 (mm^4)
  const I = (b * t * t * t) / 12;
  const eulerPcrN = (Math.PI * Math.PI * E * I) / (L * L);
  const eulerPcrKn = eulerPcrN / 1000;

  const loadRatio = eulerPcrKn > 0 ? P / eulerPcrKn : 0;
  const buckled = P >= eulerPcrKn * 0.995;

  const computeW = (pKn: number): number => {
    if (pKn <= 0) return 0;
    if (pKn >= eulerPcrKn * 0.995) {
      return e0 / (1 / 0.995 - 1);
    }
    return e0 / (eulerPcrKn / pKn - 1);
  };

  const southwellDeflectionMm = computeW(P);
  const totalDeflectionMm = e0 + southwellDeflectionMm;

  const curve: { pKn: number; wMm: number }[] = [];
  const samples = 48;
  for (let i = 0; i <= samples; i++) {
    const frac = (i / samples) * 0.96;
    const pSample = frac * eulerPcrKn;
    curve.push({ pKn: pSample, wMm: computeW(pSample) });
  }

  return {
    membraneRigidityC,
    bendingRigidityD,
    rigidityRatioDoverC,
    eulerPcrKn,
    loadRatio,
    southwellDeflectionMm,
    totalDeflectionMm,
    buckled,
    curve
  };
}

export interface WierzbickiCrushInput {
  /** Square tube outer/mean side width b (mm). */
  widthMm: number;
  /** Wall thickness t (mm). */
  thicknessMm: number;
  /** Material flow / yield stress sigma_0 (MPa). */
  flowStressMpa: number;
  /** Material density rho (kg/m^3, default 7850 for steel, 2700 for Al). */
  densityKgM3?: number;
  /** Tube length L (mm, default 240). */
  lengthMm?: number;
  /** Current axial crush stroke delta (mm, optional). */
  strokeMm?: number;
}

export interface WierzbickiCrushResult {
  /** Plastic hinge moment capacity per unit width M_p = 0.25 * sigma_0 * t^2 (N*mm/mm = N). */
  plasticMomentMp: number;
  /** Super-folding half-wavelength H = 0.99 * b^(2/3) * t^(1/3) (mm). */
  foldHalfWavelengthH: number;
  /** Mean crushing force P_m = 13.06 * sigma_0 * t^(5/3) * b^(1/3) (kN). */
  meanCrushForceKn: number;
  /** Mean crushing force in Newtons. */
  meanCrushForceN: number;
  /** Effective axial crush stroke per full fold lobe (2H * 0.73, mm). */
  foldPitchStrokeMm: number;
  /** Specific Energy Absorption SEA = P_m / (rho * 4 * b * t) (kJ/kg). */
  seaKjPerKg: number;
  /** Absorbed energy up to current stroke (kJ). */
  absorbedEnergyKj: number;
  /** Instantaneous force at current stroke (kN). */
  instantForceKn: number;
  /** Number of active accordion folds formed at current stroke. */
  numFoldsFormed: number;
  /** Sampled sawtooth force-displacement curve [(strokeMm, forceKn), ...]. */
  forceCurve: { strokeMm: number; forceKn: number }[];
}

/**
 * Compute Wierzbicki-Abramowicz (1983) super-folding plastic hinge mechanics
 * for a thin-walled square crash tube, including M_p, fold half-wavelength H,
 * mean crushing force P_m, Specific Energy Absorption (SEA), and progressive
 * sawtooth force-displacement response.
 */
export function computeWierzbickiCrush(
  input: WierzbickiCrushInput
): WierzbickiCrushResult {
  const b = Math.max(10, input.widthMm);
  const t = Math.max(0.2, input.thicknessMm);
  const sigma0 = Math.max(20, input.flowStressMpa);
  const rho = input.densityKgM3 ?? 7850;
  const L = input.lengthMm ?? 240;
  const maxStroke = L * 0.72;
  const stroke = Math.max(0, Math.min(maxStroke, input.strokeMm ?? maxStroke * 0.6));

  // M_p = 0.25 * sigma_0 * t^2 (N)
  const plasticMomentMp = 0.25 * sigma0 * t * t;

  // H = 0.99 * b^(2/3) * t^(1/3) (mm)
  const foldHalfWavelengthH =
    0.99 * Math.pow(b, 2 / 3) * Math.pow(t, 1 / 3);

  // P_m = 13.06 * sigma_0 * t^(5/3) * b^(1/3) (N -> kN)
  const meanCrushForceN =
    13.06 * sigma0 * Math.pow(t, 5 / 3) * Math.pow(b, 1 / 3);
  const meanCrushForceKn = meanCrushForceN / 1000;

  // Effective axial stroke per complete 2H accordion fold (~0.73 * 2H)
  const foldPitchStrokeMm = 2 * foldHalfWavelengthH * 0.73;

  // SEA = P_m / (rho * A_cross) in kJ/kg:
  // A_cross = 4 * b * t (mm^2 -> 1e-6 m^2). P_m in kN -> 1e3 J/m; (1e3 / (rho * 4bt*1e-6)) in J/kg -> divide by 1000 -> kJ/kg
  const areaM2 = 4 * (b * 1e-3) * (t * 1e-3);
  const massPerMeter = rho * areaM2; // kg/m
  const seaKjPerKg = massPerMeter > 0 ? meanCrushForceKn / massPerMeter : 0;

  // Smooth periodic sawtooth oscillating around P_m (mean = P_m per fold cycle)
  const evalForceAt = (s: number): number => {
    if (s <= 0) return 0;
    const rampEnd = Math.min(6, foldPitchStrokeMm * 0.22);
    if (s < rampEnd) {
      // Initial elastic ramp to local buckling trigger peak (~1.45 * P_m)
      return meanCrushForceKn * 1.45 * (s / rampEnd);
    }
    const phase = ((s - rampEnd) / foldPitchStrokeMm) % 1;
    // Zero-mean periodic lobe wave: peak at phase=0, trough at phase=0.55
    const wave =
      0.34 * Math.cos(2 * Math.PI * phase) +
      0.11 * Math.cos(4 * Math.PI * phase);
    return Math.max(0.2 * meanCrushForceKn, meanCrushForceKn * (1 + wave));
  };

  const samples = 96;
  const forceCurve: { strokeMm: number; forceKn: number }[] = [];
  let absorbedEnergyKj = 0;
  let prevS = 0;
  let prevF = 0;

  for (let i = 0; i <= samples; i++) {
    const s = (i / samples) * maxStroke;
    const fKn = evalForceAt(s);
    forceCurve.push({ strokeMm: s, forceKn: fKn });
  }

  // Integrate absorbed energy up to current stroke via trapezoidal rule
  const intSteps = 80;
  for (let i = 1; i <= intSteps; i++) {
    const s = (i / intSteps) * stroke;
    const fKn = evalForceAt(s);
    absorbedEnergyKj += 0.5 * (prevF + fKn) * ((s - prevS) * 1e-3); // kN * m = kJ
    prevS = s;
    prevF = fKn;
  }

  const instantForceKn = evalForceAt(stroke);
  const numFoldsFormed = stroke / foldPitchStrokeMm;

  return {
    plasticMomentMp,
    foldHalfWavelengthH,
    meanCrushForceKn,
    meanCrushForceN,
    foldPitchStrokeMm,
    seaKjPerKg,
    absorbedEnergyKj,
    instantForceKn,
    numFoldsFormed,
    forceCurve
  };
}

// ============================================================================
// Lab 3.6A: 10-Mass 1D Elastic Wave Chain Integrators
// ============================================================================

export interface WaveChainInput {
  /** Number of masses (default 10). */
  numMasses?: number;
  /** Mass per node m (kg, default 1.0). */
  mass?: number;
  /** Spring stiffness k (N/m, default 400). */
  stiffness?: number;
  /** Time step dt (s). */
  dt: number;
  /** Number of steps to integrate (default 80). */
  steps: number;
}

export interface IntegratorTrajectory {
  name: "central_diff" | "backward_euler" | "newmark";
  /** Final displacements u_i (m). */
  uFinal: number[];
  /** Final velocities v_i (m/s). */
  vFinal: number[];
  /** Total energy history E(t_n) = 0.5*v^T M v + 0.5*u^T K u (J). */
  energyHistory: number[];
  /** Snapshot displacement profiles at each step (clamped for display). */
  displacementHistory: number[][];
  /** Initial energy E_0 (J). */
  initialEnergy: number;
  /** Final energy E_N (J). */
  finalEnergy: number;
  /** Maximum relative energy drift max_n |E_n - E_0| / E_0. */
  maxRelativeEnergyError: number;
  /** True if displacement diverged (> 10 * initial amplitude or non-finite). */
  diverged: boolean;
}

export interface WaveChainResult {
  numMasses: number;
  omegaMax: number;
  dtCritical: number;
  cflRatio: number;
  centralDiff: IntegratorTrajectory;
  backwardEuler: IntegratorTrajectory;
  newmark: IntegratorTrajectory;
}

/** Multiply symmetric tridiagonal K (fixed left wall at 0, free right end at N-1) by u. */
function applyWaveStiffness(u: number[], k: number): number[] {
  const n = u.length;
  const ku = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const left = i === 0 ? 0 : u[i - 1];
    const right = i === n - 1 ? u[i] : u[i + 1]; // free right end => spring force to right = 0
    ku[i] = k * (2 * u[i] - left - right);
  }
  return ku;
}

function computeWaveEnergy(u: number[], v: number[], m: number, k: number): number {
  const n = u.length;
  let ke = 0;
  let pe = 0;
  for (let i = 0; i < n; i++) {
    ke += 0.5 * m * v[i] * v[i];
    const prev = i === 0 ? 0 : u[i - 1];
    const du = u[i] - prev;
    pe += 0.5 * k * du * du;
  }
  return ke + pe;
}

/** Exact O(N) Thomas algorithm for SPD tridiagonal system (m + coeff*K) x = rhs. */
function solveWaveTridiagonal(
  m: number,
  k: number,
  coeff: number,
  rhs: number[]
): number[] {
  const n = rhs.length;
  const off = -coeff * k;
  const cPrime = new Array<number>(n).fill(0);
  const dPrime = new Array<number>(n).fill(0);

  for (let i = 0; i < n; i++) {
    const diag = m + coeff * k * (i === n - 1 ? 1 : 2);
    if (i === 0) {
      cPrime[0] = off / diag;
      dPrime[0] = rhs[0] / diag;
    } else {
      const denom = diag - off * cPrime[i - 1];
      cPrime[i] = i < n - 1 ? off / denom : 0;
      dPrime[i] = (rhs[i] - off * dPrime[i - 1]) / denom;
    }
  }

  const x = new Array<number>(n).fill(0);
  x[n - 1] = dPrime[n - 1];
  for (let i = n - 2; i >= 0; i--) {
    x[i] = dPrime[i] - cPrime[i] * x[i + 1];
  }
  return x;
}

/**
 * Integrate a 10-mass 1D elastic wave chain (clamped at left wall, free at right end)
 * under Explicit Central Difference, Implicit Backward Euler, and Newmark-beta (1/4, 1/2).
 */
export function runWaveChainIntegrators(input: WaveChainInput): WaveChainResult {
  const n = input.numMasses ?? 10;
  const m = Math.max(1e-4, input.mass ?? 1.0);
  const k = Math.max(1e-4, input.stiffness ?? 400);
  const dt = Math.max(1e-6, input.dt);
  const steps = Math.max(1, Math.min(400, Math.round(input.steps)));

  // Exact maximum eigenfrequency of fixed-free N-mass chain:
  // omega_max = 2 * sqrt(k/m) * sin((2N - 1)*pi / (2*(2N + 1)))
  const omegaMax =
    2 * Math.sqrt(k / m) * Math.sin(((2 * n - 1) * Math.PI) / (2 * (2 * n + 1)));
  const dtCritical = 2 / omegaMax;
  const cflRatio = dt / dtCritical;

  // Initial localized wave packet (clean nonzero displacements + velocities)
  const u0 = new Array<number>(n).fill(0);
  const v0 = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const dist = i - 2.0;
    u0[i] = 0.08 * Math.exp(-0.45 * dist * dist);
    v0[i] = i >= 1 && i <= 3 ? 0.6 * Math.exp(-0.5 * (i - 2) * (i - 2)) : 0;
  }
  const E0 = computeWaveEnergy(u0, v0, m, k);

  // 1. Explicit Central Difference (Velocity Verlet form for synchronous u_n, v_n)
  const runCentralDiff = (): IntegratorTrajectory => {
    let u = u0.slice();
    let v = v0.slice();
    const energyHistory: number[] = [E0];
    const displacementHistory: number[][] = [u.slice()];
    let maxRelErr = 0;
    let diverged = false;

    for (let s = 0; s < steps; s++) {
      const ku = applyWaveStiffness(u, k);
      const vHalf = v.map((vi, i) => vi - 0.5 * dt * (ku[i] / m));
      const uNext = u.map((ui, i) => ui + dt * vHalf[i]);
      const kuNext = applyWaveStiffness(uNext, k);
      const vNext = vHalf.map((vh, i) => vh - 0.5 * dt * (kuNext[i] / m));

      u = uNext;
      v = vNext;
      const e = computeWaveEnergy(u, v, m, k);
      energyHistory.push(e);
      displacementHistory.push(u.slice());

      const maxAbsU = Math.max(...u.map(Math.abs));
      if (!Number.isFinite(e) || !Number.isFinite(maxAbsU) || maxAbsU > 1.5) {
        diverged = true;
      }
      if (E0 > 0) {
        maxRelErr = Math.max(maxRelErr, Math.abs(e - E0) / E0);
      }
    }

    return {
      name: "central_diff",
      uFinal: u,
      vFinal: v,
      energyHistory,
      displacementHistory,
      initialEnergy: E0,
      finalEnergy: energyHistory[energyHistory.length - 1],
      maxRelativeEnergyError: maxRelErr,
      diverged
    };
  };

  // 2. Implicit Backward Euler: (M + dt^2 K) u_{n+1} = M (u_n + dt v_n)
  const runBackwardEuler = (): IntegratorTrajectory => {
    let u = u0.slice();
    let v = v0.slice();
    const energyHistory: number[] = [E0];
    const displacementHistory: number[][] = [u.slice()];
    let maxRelErr = 0;

    for (let s = 0; s < steps; s++) {
      const rhs = u.map((ui, i) => m * (ui + dt * v[i]));
      const uNext = solveWaveTridiagonal(m, k, dt * dt, rhs);
      const vNext = uNext.map((un, i) => (un - u[i]) / dt);

      u = uNext;
      v = vNext;
      const e = computeWaveEnergy(u, v, m, k);
      energyHistory.push(e);
      displacementHistory.push(u.slice());
      if (E0 > 0) maxRelErr = Math.max(maxRelErr, Math.abs(e - E0) / E0);
    }

    return {
      name: "backward_euler",
      uFinal: u,
      vFinal: v,
      energyHistory,
      displacementHistory,
      initialEnergy: E0,
      finalEnergy: energyHistory[energyHistory.length - 1],
      maxRelativeEnergyError: maxRelErr,
      diverged: false
    };
  };

  // 3. Newmark-beta (beta = 1/4, gamma = 1/2): exact energy-conserving trapezoidal rule
  const runNewmark = (): IntegratorTrajectory => {
    const beta = 0.25;
    const gamma = 0.5;
    let u = u0.slice();
    let v = v0.slice();
    const ku0 = applyWaveStiffness(u, k);
    let a = ku0.map((val) => -val / m);
    const energyHistory: number[] = [E0];
    const displacementHistory: number[][] = [u.slice()];
    let maxRelErr = 0;

    for (let s = 0; s < steps; s++) {
      const uPred = u.map(
        (ui, i) => ui + dt * v[i] + dt * dt * (0.5 - beta) * a[i]
      );
      const vPred = v.map((vi, i) => vi + dt * (1 - gamma) * a[i]);
      const kuPred = applyWaveStiffness(uPred, k);
      const rhs = kuPred.map((val) => -val);

      const aNext = solveWaveTridiagonal(m, k, beta * dt * dt, rhs);
      const uNext = uPred.map((up, i) => up + beta * dt * dt * aNext[i]);
      const vNext = vPred.map((vp, i) => vp + gamma * dt * aNext[i]);

      u = uNext;
      v = vNext;
      a = aNext;
      const e = computeWaveEnergy(u, v, m, k);
      energyHistory.push(e);
      displacementHistory.push(u.slice());
      if (E0 > 0) maxRelErr = Math.max(maxRelErr, Math.abs(e - E0) / E0);
    }

    return {
      name: "newmark",
      uFinal: u,
      vFinal: v,
      energyHistory,
      displacementHistory,
      initialEnergy: E0,
      finalEnergy: energyHistory[energyHistory.length - 1],
      maxRelativeEnergyError: maxRelErr,
      diverged: false
    };
  };

  return {
    numMasses: n,
    omegaMax,
    dtCritical,
    cflRatio,
    centralDiff: runCentralDiff(),
    backwardEuler: runBackwardEuler(),
    newmark: runNewmark()
  };
}

// ============================================================================
// Lab 3.6B: 4-Bar Closed Kinematic Linkage Constraint Projection
// ============================================================================

export interface FourBarInput {
  /** Time step dt (s). */
  dt: number;
  /** Number of steps to simulate (default 60). */
  steps: number;
  /** Crank angular drive impulse / gravity scale (default 1.0). */
  gravity?: number;
}

export interface FourBarStateSnapshot {
  xb: number;
  yb: number;
  xc: number;
  yc: number;
  /** Max absolute link length error (m). */
  maxDrift: number;
}

export interface FourBarResult {
  ax: number;
  ay: number;
  dx: number;
  dy: number;
  L1: number;
  L2: number;
  L3: number;
  L4: number;
  uncorrected: FourBarStateSnapshot[];
  baumgarte: FourBarStateSnapshot[];
  padmm: FourBarStateSnapshot[];
}

/**
 * Simulate a closed 4-bar planar linkage comparing:
 *   1. Uncorrected velocity-level projection (curvature drift tears joints apart)
 *   2. Baumgarte velocity+position stabilization
 *   3. P-ADMM (Kamino-style augmented Lagrangian alternating constraint projection)
 */
export function runFourBarLinkage(input: FourBarInput): FourBarResult {
  const dt = Math.max(1e-4, input.dt);
  const steps = Math.max(1, Math.min(240, Math.round(input.steps)));
  const grav = input.gravity ?? 9.81;

  // Grashof-valid linkage dimensions (m)
  const ax = 0;
  const ay = 0;
  const L1 = 0.7; // crank A-B
  const L2 = 1.25; // coupler B-C
  const L3 = 1.0; // rocker C-D
  const L4 = 1.4; // ground A-D
  const dx = L4;
  const dy = 0;

  // Exact initial geometry from angle theta1 = 62 deg
  const th1 = (62 * Math.PI) / 180;
  const xb0 = ax + L1 * Math.cos(th1);
  const yb0 = ay + L1 * Math.sin(th1);
  // Circle-circle intersection for C given B and D
  const dBD = Math.hypot(dx - xb0, dy - yb0);
  const aDist = (L2 * L2 - L3 * L3 + dBD * dBD) / (2 * dBD);
  const hDist = Math.sqrt(Math.max(0, L2 * L2 - aDist * aDist));
  const ux = (dx - xb0) / dBD;
  const uy = (dy - yb0) / dBD;
  const xc0 = xb0 + aDist * ux - hDist * uy;
  const yc0 = yb0 + aDist * uy + hDist * ux;

  // Constraint residual g(q) = [|B-A|-L1, |C-B|-L2, |C-D|-L3]
  const evalG = (q: [number, number, number, number]): [number, number, number] => {
    const r1 = Math.hypot(q[0] - ax, q[1] - ay);
    const r2 = Math.hypot(q[2] - q[0], q[3] - q[1]);
    const r3 = Math.hypot(q[2] - dx, q[3] - dy);
    return [r1 - L1, r2 - L2, r3 - L3];
  };

  // Constraint Jacobian J (3x4)
  const evalJ = (q: [number, number, number, number]): number[][] => {
    const r1 = Math.max(1e-9, Math.hypot(q[0] - ax, q[1] - ay));
    const r2 = Math.max(1e-9, Math.hypot(q[2] - q[0], q[3] - q[1]));
    const r3 = Math.max(1e-9, Math.hypot(q[2] - dx, q[3] - dy));
    const n1x = (q[0] - ax) / r1;
    const n1y = (q[1] - ay) / r1;
    const n2x = (q[2] - q[0]) / r2;
    const n2y = (q[3] - q[1]) / r2;
    const n3x = (q[2] - dx) / r3;
    const n3y = (q[3] - dy) / r3;
    return [
      [n1x, n1y, 0, 0],
      [-n2x, -n2y, n2x, n2y],
      [0, 0, n3x, n3y]
    ];
  };

  const projectVelocity = (
    q: [number, number, number, number],
    vFree: [number, number, number, number],
    rhsBias: [number, number, number]
  ): [number, number, number, number] => {
    const J = evalJ(q);
    // Solve (J J^T + reg*I) lam = J vFree - rhsBias, v = vFree - J^T lam
    const A: number[][] = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];
    const b = [0, 0, 0];
    for (let r = 0; r < 3; r++) {
      let jv = 0;
      for (let k = 0; k < 4; k++) jv += J[r][k] * vFree[k];
      b[r] = jv - rhsBias[r];
      for (let c = 0; c < 3; c++) {
        let dot = 0;
        for (let k = 0; k < 4; k++) dot += J[r][k] * J[c][k];
        A[r][c] = dot + (r === c ? 1e-9 : 0);
      }
    }
    const lam = solveDenseLinearSystem(A, b);
    const vOut: [number, number, number, number] = [...vFree];
    for (let k = 0; k < 4; k++) {
      for (let r = 0; r < 3; r++) {
        vOut[k] -= J[r][k] * lam[r];
      }
    }
    return vOut;
  };

  const runMethod = (
    mode: "uncorrected" | "baumgarte" | "padmm"
  ): FourBarStateSnapshot[] => {
    let q: [number, number, number, number] = [xb0, yb0, xc0, yc0];
    // Initial tangent crank velocity
    let v: [number, number, number, number] = projectVelocity(
      q,
      [-2.2 * Math.sin(th1), 2.2 * Math.cos(th1), -1.0, 0.4],
      [0, 0, 0]
    );

    const snaps: FourBarStateSnapshot[] = [
      {
        xb: q[0],
        yb: q[1],
        xc: q[2],
        yc: q[3],
        maxDrift: Math.max(...evalG(q).map(Math.abs))
      }
    ];

    for (let s = 0; s < steps; s++) {
      // External gravity + crank drive force
      const r1 = Math.max(1e-6, Math.hypot(q[0] - ax, q[1] - ay));
      const tx = -(q[1] - ay) / r1;
      const ty = (q[0] - ax) / r1;
      const drive = 3.5;
      const vFree: [number, number, number, number] = [
        v[0] + dt * (drive * tx),
        v[1] + dt * (drive * ty - grav * 0.4),
        v[2],
        v[3] - dt * grav * 0.4
      ];

      if (mode === "uncorrected") {
        // Pure velocity-level constraint without position stabilization -> curvature drift!
        v = projectVelocity(q, vFree, [0, 0, 0]);
        q = [
          q[0] + dt * v[0],
          q[1] + dt * v[1],
          q[2] + dt * v[2],
          q[3] + dt * v[3]
        ];
      } else if (mode === "baumgarte") {
        const g = evalG(q);
        const beta = 0.25 / dt;
        v = projectVelocity(q, vFree, [-beta * g[0], -beta * g[1], -beta * g[2]]);
        q = [
          q[0] + dt * v[0],
          q[1] + dt * v[1],
          q[2] + dt * v[2],
          q[3] + dt * v[3]
        ];
      } else {
        // P-ADMM / Kamino-style alternating primal-dual projection on position manifold
        const qPrev = q;
        v = projectVelocity(q, vFree, [0, 0, 0]);
        let qCand: [number, number, number, number] = [
          q[0] + dt * v[0],
          q[1] + dt * v[1],
          q[2] + dt * v[2],
          q[3] + dt * v[3]
        ];
        let dual: [number, number, number] = [0, 0, 0];
        const rho = 250;
        for (let it = 0; it < 12; it++) {
          const g = evalG(qCand);
          if (Math.max(...g.map(Math.abs)) < 1e-9) break;
          const J = evalJ(qCand);
          const A: number[][] = [
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
          ];
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
              let dot = 0;
              for (let k = 0; k < 4; k++) dot += J[r][k] * J[c][k];
              A[r][c] = dot + (r === c ? 1 / rho : 0);
            }
          }
          const rhs = [g[0] + dual[0] / rho, g[1] + dual[1] / rho, g[2] + dual[2] / rho];
          const dLam = solveDenseLinearSystem(A, rhs);
          for (let k = 0; k < 4; k++) {
            for (let r = 0; r < 3; r++) {
              qCand[k] -= J[r][k] * dLam[r];
            }
          }
          const gAfter = evalG(qCand);
          dual = [dual[0] + rho * gAfter[0], dual[1] + rho * gAfter[1], dual[2] + rho * gAfter[2]];
        }
        q = qCand;
        v = [
          (q[0] - qPrev[0]) / dt,
          (q[1] - qPrev[1]) / dt,
          (q[2] - qPrev[2]) / dt,
          (q[3] - qPrev[3]) / dt
        ];
      }

      const gFinal = evalG(q);
      snaps.push({
        xb: q[0],
        yb: q[1],
        xc: q[2],
        yc: q[3],
        maxDrift: Math.max(...gFinal.map(Math.abs))
      });
    }
    return snaps;
  };

  return {
    ax,
    ay,
    dx,
    dy,
    L1,
    L2,
    L3,
    L4,
    uncorrected: runMethod("uncorrected"),
    baumgarte: runMethod("baumgarte"),
    padmm: runMethod("padmm")
  };
}

// ============================================================================
// Lab 3.6C: 4-Block Vertical Contact Tower Solver Comparison
// ============================================================================

export type ContactSolverMethod = "penalty" | "pgs" | "xpbd" | "mujoco" | "ipc";

export interface ContactTowerInput {
  /** Time step dt (s, e.g. 0.016). */
  dt: number;
  /** Number of solver iterations per frame (e.g. 4..40). */
  iterations: number;
  /** Mass multiplier on the top block (e.g. 1..10 kg) to stress mass ratios. */
  topMassRatio?: number;
  /** Penalty / XPBD stiffness k (N/m, default 12000). */
  stiffness?: number;
  /** Number of simulation steps (default 45). */
  steps?: number;
  /** IPC barrier distance d_hat (m, default 0.015). */
  dHat?: number;
}

export interface ContactTowerMethodResult {
  method: ContactSolverMethod;
  /** Block center elevations z_0..z_3 (m). */
  centersZ: [number, number, number, number];
  /** Block heights h_0..h_3 (m). */
  heights: [number, number, number, number];
  /** Contact gaps [d_ground, d_01, d_12, d_23] (m). */
  gaps: [number, number, number, number];
  /** Minimum gap across all contacts (m; < 0 means penetration!). */
  minGap: number;
  /** Maximum penetration depth max(0, -minGap) (m). */
  maxPenetration: number;
  /** Computed contact impulses / forces (N or N*s). */
  impulses: [number, number, number, number];
  /** True if strict non-penetration (minGap > 0) holds. */
  strictlyNonPenetrating: boolean;
}

export interface ContactTowerResult {
  dt: number;
  iterations: number;
  heights: [number, number, number, number];
  masses: [number, number, number, number];
  penalty: ContactTowerMethodResult;
  pgs: ContactTowerMethodResult;
  xpbd: ContactTowerMethodResult;
  mujoco: ContactTowerMethodResult;
  ipc: ContactTowerMethodResult;
}

/**
 * Simulate a 4-block vertical contact stack under gravity using 5 contact solvers:
 * Penalty, Projected Gauss-Seidel (PGS), XPBD, MuJoCo soft convex dual, and IPC log-barrier.
 */
export function solveContactTower(input: ContactTowerInput): ContactTowerResult {
  const dt = Math.max(1e-4, input.dt);
  const iters = Math.max(1, Math.min(80, Math.round(input.iterations)));
  const topMult = Math.max(1, input.topMassRatio ?? 5);
  const kStiff = Math.max(500, input.stiffness ?? 12000);
  const steps = Math.max(5, Math.min(180, Math.round(input.steps ?? 45)));
  const dHat = Math.max(0.002, input.dHat ?? 0.015);
  const gGrav = 9.81;

  const h: [number, number, number, number] = [0.24, 0.24, 0.24, 0.24];
  const m: [number, number, number, number] = [1.0, 1.0, 1.0, topMult];
  const invM = m.map((mi) => 1 / mi);

  // Initial stacked positions with small positive separation gaps so IPC starts feasible (d > 0)
  const initZ = (): [number, number, number, number] => {
    const z0 = h[0] * 0.5 + 0.008;
    const z1 = z0 + 0.5 * (h[0] + h[1]) + 0.01;
    const z2 = z1 + 0.5 * (h[1] + h[2]) + 0.012;
    const z3 = z2 + 0.5 * (h[2] + h[3]) + 0.015;
    return [z0, z1, z2, z3];
  };

  const computeGaps = (z: number[]): [number, number, number, number] => [
    z[0] - 0.5 * h[0],
    z[1] - 0.5 * h[1] - (z[0] + 0.5 * h[0]),
    z[2] - 0.5 * h[2] - (z[1] + 0.5 * h[1]),
    z[3] - 0.5 * h[3] - (z[2] + 0.5 * h[2])
  ];

  // Delassus diagonal and off-diagonal for 4 vertical contacts:
  // J = [[1,0,0,0],[-1,1,0,0],[0,-1,1,0],[0,0,-1,1]]
  const buildDelassus = (): number[][] => {
    const J = [
      [1, 0, 0, 0],
      [-1, 1, 0, 0],
      [0, -1, 1, 0],
      [0, 0, -1, 1]
    ];
    const W = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += J[r][k] * invM[k] * J[c][k];
        W[r][c] = s;
      }
    }
    return W;
  };
  const W = buildDelassus();

  const packageResult = (
    method: ContactSolverMethod,
    z: [number, number, number, number],
    impulses: [number, number, number, number]
  ): ContactTowerMethodResult => {
    const gaps = computeGaps(z);
    const minGap = Math.min(...gaps);
    return {
      method,
      centersZ: z,
      heights: [...h] as [number, number, number, number],
      gaps,
      minGap,
      maxPenetration: Math.max(0, -minGap),
      impulses,
      strictlyNonPenetrating: minGap > 0
    };
  };

  // 1. Penalty Method
  const runPenalty = (): ContactTowerMethodResult => {
    const z = initZ();
    const v = [0, 0, 0, 0];
    let lastF: [number, number, number, number] = [0, 0, 0, 0];
    const cDamp = 45;
    for (let s = 0; s < steps; s++) {
      const gaps = computeGaps(z);
      const relV = [v[0], v[1] - v[0], v[2] - v[1], v[3] - v[2]];
      const fc: [number, number, number, number] = [0, 0, 0, 0];
      for (let j = 0; j < 4; j++) {
        if (gaps[j] < 0) {
          fc[j] = Math.max(0, -kStiff * gaps[j] - cDamp * relV[j]);
        }
      }
      lastF = fc;
      for (let i = 0; i < 4; i++) {
        const netUp = fc[i] - (i < 3 ? fc[i + 1] : 0) - m[i] * gGrav;
        v[i] += dt * netUp * invM[i];
        z[i] += dt * v[i];
      }
    }
    return packageResult("penalty", z, lastF);
  };

  // 2. Projected Gauss-Seidel (PGS) on Delassus velocity LCP
  const runPgs = (): ContactTowerMethodResult => {
    const z = initZ();
    const v = [0, 0, 0, 0];
    let lastLam: [number, number, number, number] = [0, 0, 0, 0];
    for (let s = 0; s < steps; s++) {
      const vStar = v.map((vi) => vi - dt * gGrav);
      const gaps = computeGaps(z);
      const rhs = [
        vStar[0] + Math.max(0, gaps[0]) / dt,
        vStar[1] - vStar[0] + Math.max(0, gaps[1]) / dt,
        vStar[2] - vStar[1] + Math.max(0, gaps[2]) / dt,
        vStar[3] - vStar[2] + Math.max(0, gaps[3]) / dt
      ];
      // Baumgarte-free exact gap clamping: only add positive gap allowance; negative gaps push back slightly
      for (let j = 0; j < 4; j++) {
        const gPrev = gaps[j];
        const vRelStar = j === 0 ? vStar[0] : vStar[j] - vStar[j - 1];
        rhs[j] = vRelStar + (gPrev > 0 ? gPrev / dt : 0.2 * gPrev / dt);
      }

      const lam = [0, 0, 0, 0];
      for (let it = 0; it < iters; it++) {
        for (let j = 0; j < 4; j++) {
          let wSum = 0;
          for (let c = 0; c < 4; c++) {
            if (c !== j) wSum += W[j][c] * lam[c];
          }
          lam[j] = Math.max(0, -(rhs[j] + wSum) / W[j][j]);
        }
      }
      lastLam = [lam[0], lam[1], lam[2], lam[3]];

      for (let i = 0; i < 4; i++) {
        const netImp = lam[i] - (i < 3 ? lam[i + 1] : 0);
        v[i] = vStar[i] + netImp * invM[i];
        z[i] += dt * v[i];
      }
    }
    return packageResult("pgs", z, lastLam);
  };

  // 3. XPBD (Macklin et al. 2016) with alpha_tilde = 1 / (k * dt^2)
  const runXpbd = (): ContactTowerMethodResult => {
    const z = initZ();
    const v = [0, 0, 0, 0];
    const alphaTilde = 1 / (kStiff * dt * dt);
    let lastLam: [number, number, number, number] = [0, 0, 0, 0];

    for (let s = 0; s < steps; s++) {
      const zPrev = [...z];
      for (let i = 0; i < 4; i++) {
        v[i] -= dt * gGrav;
        z[i] += dt * v[i];
      }
      const lam = [0, 0, 0, 0];
      for (let it = 0; it < iters; it++) {
        // Ground-block 0
        const d0 = z[0] - 0.5 * h[0];
        if (d0 < 0 || lam[0] > 0) {
          const dl = (-d0 - alphaTilde * lam[0]) / (invM[0] + alphaTilde);
          const lNew = Math.max(0, lam[0] + dl);
          const dEff = lNew - lam[0];
          lam[0] = lNew;
          z[0] += dEff * invM[0];
        }
        // Inter-block contacts j = 1..3
        for (let j = 1; j < 4; j++) {
          const dj = z[j] - 0.5 * h[j] - (z[j - 1] + 0.5 * h[j - 1]);
          if (dj < 0 || lam[j] > 0) {
            const dl =
              (-dj - alphaTilde * lam[j]) / (invM[j - 1] + invM[j] + alphaTilde);
            const lNew = Math.max(0, lam[j] + dl);
            const dEff = lNew - lam[j];
            lam[j] = lNew;
            z[j - 1] -= dEff * invM[j - 1];
            z[j] += dEff * invM[j];
          }
        }
      }
      lastLam = [lam[0], lam[1], lam[2], lam[3]];
      for (let i = 0; i < 4; i++) {
        v[i] = (z[i] - zPrev[i]) / dt;
      }
    }
    return packageResult("xpbd", z, lastLam);
  };

  // 4. MuJoCo Soft Convex Dual: min_{lam>=0} 0.5 lam^T (W + R) lam + lam^T (J v* - a_ref * dt)
  const runMujoco = (): ContactTowerMethodResult => {
    const z = initZ();
    const v = [0, 0, 0, 0];
    // Regularizer R proportional to diagonal of W (impedance d ~ 0.9)
    const dImp = 0.9;
    const R = W.map((row, j) => ((1 - dImp) / dImp) * row[j]);
    const tau = Math.max(dt * 1.5, 0.02);
    let lastLam: [number, number, number, number] = [0, 0, 0, 0];

    for (let s = 0; s < steps; s++) {
      const vStar = v.map((vi) => vi - dt * gGrav);
      const gaps = computeGaps(z);
      const rhs = [0, 0, 0, 0];
      for (let j = 0; j < 4; j++) {
        const vRelStar = j === 0 ? vStar[0] : vStar[j] - vStar[j - 1];
        // Soft reference acceleration pulling penetrating gaps back over timescale tau
        const aRef = gaps[j] < 0 ? (-2 * gaps[j]) / (tau * tau) : 0;
        const gapAllow = gaps[j] > 0 ? gaps[j] / dt : 0;
        rhs[j] = vRelStar + gapAllow - aRef * dt;
      }

      const lam = [0, 0, 0, 0];
      for (let it = 0; it < Math.max(iters, 12); it++) {
        for (let j = 0; j < 4; j++) {
          let wSum = 0;
          for (let c = 0; c < 4; c++) {
            if (c !== j) wSum += W[j][c] * lam[c];
          }
          lam[j] = Math.max(0, -(rhs[j] + wSum) / (W[j][j] + R[j]));
        }
      }
      lastLam = [lam[0], lam[1], lam[2], lam[3]];

      for (let i = 0; i < 4; i++) {
        const netImp = lam[i] - (i < 3 ? lam[i + 1] : 0);
        v[i] = vStar[i] + netImp * invM[i];
        z[i] += dt * v[i];
      }
    }
    return packageResult("mujoco", z, lastLam);
  };

  // 5. IPC Log-Barrier (Li et al. 2020): b(d) = -(d - d_hat)^2 * ln(d / d_hat) for 0 < d < d_hat
  // Minimizing incremental potential E(z) = 0.5/dt^2 (z - z_hat)^T M (z - z_hat) + kappa * sum b(d_j(z))
  // via damped Newton with exact feasibility/CCD step-size filter guaranteeing d_j > 0 ALWAYS!
  const runIpc = (): ContactTowerMethodResult => {
    let z = initZ();
    let v = [0, 0, 0, 0];
    // Barrier stiffness kappa scaled so equilibrium barrier gap sits comfortably inside (0, dHat)
    const totalWeight = m.reduce((acc, mi) => acc + mi * gGrav, 0);
    const kappa = Math.max(15, totalWeight / (0.15 * dHat));

    const barrierVal = (d: number): number => {
      if (d >= dHat) return 0;
      const u = d - dHat;
      return -u * u * Math.log(d / dHat);
    };
    const barrierGrad = (d: number): number => {
      if (d >= dHat) return 0;
      const u = d - dHat;
      return -2 * u * Math.log(d / dHat) - (u * u) / d;
    };
    const barrierHess = (d: number): number => {
      if (d >= dHat) return 0;
      const u = d - dHat;
      return -2 * Math.log(d / dHat) - (4 * u) / d + (u * u) / (d * d);
    };

    let lastF: [number, number, number, number] = [0, 0, 0, 0];

    for (let s = 0; s < steps; s++) {
      const zHat = z.map((zi, i) => zi + dt * v[i] - 0.5 * dt * dt * gGrav);
      const zPrev = z.slice();
      let zCurr = z.slice();

      const evalPotential = (zc: number[]): number => {
        let e = 0;
        for (let i = 0; i < 4; i++) {
          const dz = zc[i] - zHat[i];
          e += 0.5 * (m[i] / (dt * dt)) * dz * dz;
        }
        const gaps = computeGaps(zc);
        for (let j = 0; j < 4; j++) {
          if (gaps[j] <= 0) return Infinity;
          e += kappa * barrierVal(gaps[j]);
        }
        return e;
      };

      const maxNewton = Math.max(8, iters);
      for (let nit = 0; nit < maxNewton; nit++) {
        const gaps = computeGaps(zCurr);
        const grad = [0, 0, 0, 0];
        const H = Array.from({ length: 4 }, () => [0, 0, 0, 0]);

        for (let i = 0; i < 4; i++) {
          const mOverDt2 = m[i] / (dt * dt);
          grad[i] += mOverDt2 * (zCurr[i] - zHat[i]);
          H[i][i] += mOverDt2;
        }

        // Ground contact j=0
        if (gaps[0] < dHat) {
          const bp = kappa * barrierGrad(gaps[0]);
          const bpp = kappa * barrierHess(gaps[0]);
          grad[0] += bp;
          H[0][0] += bpp;
        }
        // Inter-block contacts j=1..3
        for (let j = 1; j < 4; j++) {
          if (gaps[j] < dHat) {
            const bp = kappa * barrierGrad(gaps[j]);
            const bpp = kappa * barrierHess(gaps[j]);
            grad[j - 1] -= bp;
            grad[j] += bp;
            H[j - 1][j - 1] += bpp;
            H[j][j] += bpp;
            H[j - 1][j] -= bpp;
            H[j][j - 1] -= bpp;
          }
        }

        const gradNorm = Math.hypot(...grad);
        if (gradNorm < 1e-8) break;

        const negGrad = grad.map((gVal) => -gVal);
        const dz = solveDenseLinearSystem(H, negGrad);

        // Exact 1D CCD / TOI upper bound so no gap ever reaches <= 0
        let alpha = 1.0;
        const dd0 = dz[0];
        if (dd0 < 0) {
          alpha = Math.min(alpha, 0.9 * (gaps[0] / -dd0));
        }
        for (let j = 1; j < 4; j++) {
          const ddj = dz[j] - dz[j - 1];
          if (ddj < 0) {
            alpha = Math.min(alpha, 0.9 * (gaps[j] / -ddj));
          }
        }

        const eCurr = evalPotential(zCurr);
        let accepted = false;
        for (let ls = 0; ls < 24; ls++) {
          const zTry = zCurr.map((zi, i) => zi + alpha * dz[i]);
          const gTry = computeGaps(zTry);
          if (Math.min(...gTry) > 0 && evalPotential(zTry) <= eCurr + 1e-12) {
            zCurr = zTry;
            accepted = true;
            break;
          }
          alpha *= 0.5;
        }
        if (!accepted) break;
      }

      z = zCurr as [number, number, number, number];
      v = z.map((zi, i) => (zi - zPrev[i]) / dt);
      const gapsFinal = computeGaps(z);
      lastF = [
        -kappa * barrierGrad(gapsFinal[0]),
        -kappa * barrierGrad(gapsFinal[1]),
        -kappa * barrierGrad(gapsFinal[2]),
        -kappa * barrierGrad(gapsFinal[3])
      ];
    }

    return packageResult("ipc", z, lastF);
  };

  return {
    dt,
    iterations: iters,
    heights: [...h] as [number, number, number, number],
    masses: [...m] as [number, number, number, number],
    penalty: runPenalty(),
    pgs: runPgs(),
    xpbd: runXpbd(),
    mujoco: runMujoco(),
    ipc: runIpc()
  };
}
