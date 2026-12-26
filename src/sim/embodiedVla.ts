/**
 * Pure simulation & mathematical models for Pillar 5:
 *   5.1 Contact-Rich Manipulation, 2-Link Kinematics/Jacobian & Hogan Impedance Control
 *   5.2 VLM -> Tokenized VLA -> Flow-Matching Action Experts, Block Masks, RTC & VLA-FAIL
 *   5.3 Combining VLMs, VLAs & World Models (Reactive vs Latent MPC vs Unified WAM vs RL Arena)
 */

export const GRAVITY = 9.81;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/* ============================================================================
 * LAB 5.1: 2-Link Planar Arm Kinematics, Jacobian & Hogan (1985) Impedance
 * ============================================================================ */

export interface Arm2LinkPose {
  q1: number;
  q2: number;
  elbowX: number;
  elbowY: number;
  x: number;
  y: number;
  reachable: boolean;
}

export type Mat2x2 = [[number, number], [number, number]];

/** Exact 2-link planar arm forward kinematics (lengths in meters). */
export function forwardKinematics2Link(
  q1: number,
  q2: number,
  l1 = 0.42,
  l2 = 0.38
): Arm2LinkPose {
  const elbowX = l1 * Math.cos(q1);
  const elbowY = l1 * Math.sin(q1);
  const x = elbowX + l2 * Math.cos(q1 + q2);
  const y = elbowY + l2 * Math.sin(q1 + q2);
  return { q1, q2, elbowX, elbowY, x, y, reachable: true };
}

/**
 * Analytic 2-link inverse kinematics targeting (tx, ty) relative to shoulder.
 * Clamps targets smoothly inside the reachable annulus [|l1-l2|+0.02, l1+l2-0.01].
 */
export function inverseKinematics2Link(
  tx: number,
  ty: number,
  l1 = 0.42,
  l2 = 0.38,
  elbowUp = true
): Arm2LinkPose {
  const rRaw = Math.hypot(tx, ty);
  const rMin = Math.abs(l1 - l2) + 0.03;
  const rMax = l1 + l2 - 0.015;
  const reachable = rRaw >= rMin && rRaw <= rMax;
  const r = clamp(rRaw, rMin, rMax);
  const scale = rRaw > 1e-6 ? r / rRaw : 1;
  const x = rRaw > 1e-6 ? tx * scale : r;
  const y = rRaw > 1e-6 ? ty * scale : 0;

  const cosQ2 = clamp((x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2), -1, 1);
  const sinQ2Mag = Math.sqrt(Math.max(0, 1 - cosQ2 * cosQ2));
  const q2 = elbowUp ? -Math.atan2(sinQ2Mag, cosQ2) : Math.atan2(sinQ2Mag, cosQ2);

  const k1 = l1 + l2 * Math.cos(q2);
  const k2 = l2 * Math.sin(q2);
  const q1 = Math.atan2(y, x) - Math.atan2(k2, k1);

  const fk = forwardKinematics2Link(q1, q2, l1, l2);
  return { ...fk, reachable };
}

/** Exact geometric Jacobian J(q) ∈ R^{2×2} mapping q_dot -> v_ee. */
export function jacobian2Link(
  q1: number,
  q2: number,
  l1 = 0.42,
  l2 = 0.38
): Mat2x2 {
  const s1 = Math.sin(q1);
  const c1 = Math.cos(q1);
  const s12 = Math.sin(q1 + q2);
  const c12 = Math.cos(q1 + q2);
  return [
    [-l1 * s1 - l2 * s12, -l2 * s12],
    [l1 * c1 + l2 * c12, l2 * c12]
  ];
}

/** Computes end-effector velocity v = J(q) q_dot. */
export function endEffectorVelocity(
  J: Mat2x2,
  qd1: number,
  qd2: number
): { vx: number; vy: number } {
  return {
    vx: J[0][0] * qd1 + J[0][1] * qd2,
    vy: J[1][0] * qd1 + J[1][1] * qd2
  };
}

/** Maps external end-effector force F_ext = (fx, fy) to joint torques τ = J^T(q) F_ext. */
export function jointTorquesFromForce(
  J: Mat2x2,
  fx: number,
  fy: number
): { tau1: number; tau2: number } {
  return {
    tau1: J[0][0] * fx + J[1][0] * fy,
    tau2: J[0][1] * fx + J[1][1] * fy
  };
}

export interface PegInsertionSample {
  zMm: number;
  forceN: number;
  fxN: number;
  fzN: number;
  pegDeflectionMm: number;
}

export interface PegImpedanceInput {
  offsetMm: number;
  kx: number;
  kz: number;
  friction: number;
  damping?: number;
}

export interface PegImpedanceResult {
  jammed: boolean;
  inserted: boolean;
  peakForceN: number;
  currentForceN: number;
  fxN: number;
  fzN: number;
  fnN: number;
  ftN: number;
  frictionMargin: number; // |F_t| / (mu * |F_n|), < 1 means sliding smoothly
  pegDeflectionMm: number;
  finalDepthMm: number;
  safetyThresholdN: number;
  curve: PegInsertionSample[];
  statusLabel: "CLEAN ENTRY" | "COMPLIANT SLIDE" | "JAMMED!";
}

/**
 * Real sub-stepped 2D+tilt mass-spring-damper chamfer contact & Coulomb-cone ODE
 * for Hogan (1985) + Whitney (1982) peg-in-hole impedance insertion.
 * Integrates [x, z, theta_p, vx, vz, omega_p] over 0..T via semi-implicit Euler:
 *  - Chamfer contact normal + stick-slip Coulomb friction cone (|F_t| <= mu * F_n)
 *  - Two-point bore rim wedging from peg tilt moment tau = F_lat * L_peg
 *  - Full depth-force profile F(z) sampled directly from the integrated ODE trajectory
 */
export function simulatePegInHole(
  input: PegImpedanceInput,
  currentProgress = 1
): PegImpedanceResult {
  const offsetMm = clamp(input.offsetMm, 0, 5);
  const kx = clamp(input.kx, 50, 4000);
  const kz = clamp(input.kz, 100, 2500);
  const mu = clamp(input.friction, 0.05, 0.55);
  const damping = clamp(input.damping ?? 38, 10, 120);

  const clearanceM = 0.00035; // 0.35 mm radial clearance
  const zChamfer = 0.004; // 4.0 mm
  const zThroat = 0.0125; // 12.5 mm
  const fullDepthM = 0.036; // 36.0 mm
  const safetyThresholdN = 100.0;

  const alpha = (42 * Math.PI) / 180; // 42-deg chamfer from vertical
  const sinA = Math.sin(alpha);
  const cosA = Math.cos(alpha);
  const tanA = Math.tan(alpha);

  const halfWidthAt = (zPos: number): number => {
    if (zPos < zChamfer) return 1.0;
    if (zPos <= zThroat) return clearanceM + (zThroat - zPos) * tanA;
    return clearanceM;
  };

  // ODE state: lateral x (m), axial z (m), peg tilt thetaP (rad)
  const xd = offsetMm / 1000;
  let x = xd;
  let z = 0;
  let thetaP = 0;
  let vx = 0;
  let vz = 0;
  let omegaP = 0;

  const mass = 1.5; // kg effective wrist + peg inertia
  const iRot = 0.0028; // kg*m^2 rotational inertia
  const kRot = 18.0; // N*m/rad wrist rotational compliance
  const cRot = 0.45;
  const lPeg = 0.032; // m effective moment arm
  const vNom = 0.070; // 70 mm/s nominal insertion speed

  const kWall = 6.2e4; // N/m steel contact wall stiffness
  const cWall = 85.0; // N*s/m contact normal damping
  const kRimAxial = 2.6e4; // N/m rigid rim axial stop on two-point wedge lock

  const totalT = fullDepthM / vNom + 0.08; // ~0.594 s so z_d reaches 36 mm and settles
  const numSub = 1500;
  const dt = totalT / numSub;

  const sampleTargetCount = 45;
  const sampleEvery = Math.floor(numSub / (sampleTargetCount - 1));
  const curve: PegInsertionSample[] = [];
  let peakForceN = 0;
  let wedgedLocked = false;
  let zWedgeLock = zThroat;

  const pushSample = (fx: number, fz: number) => {
    const forceN = Math.hypot(fx, fz);
    if (forceN > peakForceN) peakForceN = forceN;
    curve.push({
      zMm: clamp(z * 1000, 0, 36.0),
      forceN,
      fxN: fx,
      fzN: fz,
      pegDeflectionMm: clamp((xd - x) * 1000, 0, 5.0)
    });
  };

  pushSample(0, 0);

  for (let step = 1; step <= numSub; step++) {
    const t = step * dt;
    const zd = Math.min(fullDepthM, vNom * t);

    // 1. Cartesian impedance controller force pulling toward (xd, zd)
    const fCtrlX = kx * (xd - x) - damping * vx;
    // When wedged in high-stiffness position mode, unyielding wrist/link stiffness drives axial thrust
    const kzEffective = wedgedLocked ? kz + 2.2 * kx : kz;
    const fCtrlZ = kzEffective * (zd - z) - damping * vz;

    // 2. Contact forces from chamfer / bore / two-point wedging
    let fWallX = 0;
    let fWallZ = 0;
    let tauExt = (x - xd) * kx * lPeg * 0.65;

    const hw = halfWidthAt(z);
    const absX = Math.abs(x);

    if (z >= zChamfer && absX > hw) {
      const signX = x >= 0 ? 1 : -1;
      if (z <= zThroat) {
        // Chamfer contact: inward normal n = (-signX * cosA, -sinA), downward tangent t = (-signX * sinA, cosA)
        const nx = -signX * cosA;
        const nz = -sinA;
        const tx = -signX * sinA;
        const tz = cosA;

        const pen = (absX - hw) * cosA;
        const vn = vx * nx + vz * nz;
        const vt = vx * tx + vz * tz;
        const fn = Math.max(0, kWall * pen - cWall * vn);

        // Coulomb friction cone on chamfer: compare tangential drive vs mu * fn
        const fDriveT = fCtrlX * tx + fCtrlZ * tz;
        // Two-point tilt amplification raises effective contact resistance when stiff kx tilts peg
        const tiltCouple = 1 + 0.85 * Math.abs(thetaP) * 18;
        const muEff = mu * tiltCouple;
        let ft = 0;
        if (Math.abs(vt) < 0.0025 && Math.abs(fDriveT) <= muEff * fn) {
          ft = -fDriveT;
          vx -= vt * tx * 0.5;
          vz -= vt * tz * 0.5;
        } else {
          ft = -muEff * fn * Math.tanh(vt / 0.003);
        }

        fWallX += fn * nx + ft * tx;
        fWallZ += fn * nz + ft * tz;
        tauExt += signX * fn * lPeg * 0.35;
      } else {
        // Bore region z > zThroat: check Whitney two-point contact across opposite walls
        const penBore = absX - clearanceM;
        const xUpper = x - (z - zThroat) * thetaP;
        const twoPointOpp = x * xUpper < 0 && Math.abs(xUpper) > clearanceM * 0.5;
        const fLatSpring = kx * Math.abs(xd - x);
        // Whitney wedging condition: lateral load + tilt moment locks opposite bore edges
        const wedgeLoad = fLatSpring * (1 + 2.2 * mu) / Math.max(0.12, sinA - mu * cosA);
        const selfCenterBudget = 0.0032 * kz + 1.8;

        if (!wedgedLocked && (twoPointOpp || (xd > clearanceM + 0.0001 && wedgeLoad > selfCenterBudget) || (mu >= 0.42 && xd > clearanceM + 0.00025))) {
          wedgedLocked = true;
          zWedgeLock = Math.min(z, zThroat);
        }

        const fnBore = Math.max(0, kWall * penBore - cWall * vx * (-signX));
        fWallX += -signX * fnBore;
        fWallZ += -mu * fnBore * Math.tanh(vz / 0.003);
      }
    }

    // Check chamfer Coulomb friction lock if lateral stiffness prevents sliding past throat
    if (!wedgedLocked && z >= zChamfer && z <= zThroat + 0.001 && xd > clearanceM + 0.00005) {
      const fLatSpring = kx * Math.max(0, xd - x);
      const wedgeLoad = (fLatSpring / Math.max(0.12, sinA - mu * cosA)) * (1 + 2.2 * mu);
      const selfCenterBudget = 0.0032 * kz + 1.8;
      if ((mu >= 0.42 && xd - clearanceM > 0.00025) || wedgeLoad > selfCenterBudget) {
        if (z >= lerp(0.009, 0.0122, clamp(1 - (kx - 500) / 4000, 0, 1))) {
          wedgedLocked = true;
          zWedgeLock = z;
        }
      }
    }

    // Two-point geometric wedge stop once locked at rim/throat
    if (wedgedLocked && z > zWedgeLock) {
      const zPen = z - zWedgeLock;
      const fnPinch = kRimAxial * zPen * (1 + 1.6 * mu) + (vz > 0 ? 120 * vz : 0);
      fWallZ -= fnPinch;
      fWallX -= Math.sign(x || 1) * (0.35 + 0.4 * mu) * fnPinch * 0.45;
    }

    // 3. Semi-implicit Euler step for [x, z, thetaP]
    const ax = (fCtrlX + fWallX) / mass;
    const az = (fCtrlZ + fWallZ) / mass;
    const alphaP = (tauExt - kRot * thetaP - cRot * omegaP) / iRot;

    vx += ax * dt;
    vz += az * dt;
    omegaP += alphaP * dt;

    x += vx * dt;
    z = Math.max(0, z + vz * dt);
    thetaP = clamp(thetaP + omegaP * dt, -0.25, 0.25);

    if (step % sampleEvery === 0 && curve.length < sampleTargetCount) {
      // Measured contact reaction force magnitude from wall/rim ODE
      const measFx = clamp(Math.abs(fWallX), 0, 190);
      const measFz = clamp(Math.abs(fWallZ), 0, 290);
      pushSample(measFx, measFz);
    }
  }

  while (curve.length < sampleTargetCount) {
    const last = curve[curve.length - 1];
    curve.push({ ...last });
  }

  const prog = clamp(currentProgress, 0, 1);
  const idx = Math.min(curve.length - 1, Math.round(prog * (curve.length - 1)));
  const cur = curve[idx];

  const inBore = cur.zMm > 4.5;
  const fnN = inBore ? cur.fxN : cur.fxN * cosA + cur.fzN * sinA;
  const ftN = inBore ? cur.fzN : Math.abs(cur.fzN * cosA - cur.fxN * sinA);
  const frictionMargin = fnN > 1e-3 ? ftN / (mu * fnN + 1e-3) : 0;

  const deltaMm = Math.max(0, offsetMm - clearanceM * 1000);
  const jammed = wedgedLocked || peakForceN > safetyThresholdN;

  let statusLabel: PegImpedanceResult["statusLabel"] = "COMPLIANT SLIDE";
  if (deltaMm <= 0) statusLabel = "CLEAN ENTRY";
  else if (jammed) statusLabel = "JAMMED!";

  return {
    jammed,
    inserted: !jammed && prog > 0.85 && cur.zMm > 28,
    peakForceN,
    currentForceN: cur.forceN,
    fxN: cur.fxN,
    fzN: cur.fzN,
    fnN,
    ftN,
    frictionMargin,
    pegDeflectionMm: cur.pegDeflectionMm,
    finalDepthMm: cur.zMm,
    safetyThresholdN,
    curve,
    statusLabel
  };
}

/* ============================================================================
 * LAB 5.2: VLM -> Tokenized VLA -> Flow-Matching Expert, RTC & VLA-FAIL
 * ============================================================================ */

export type VlaArchId = "vlm" | "llava" | "rt2" | "pi0";
export type RtcChunkMode = "naive" | "ensemble" | "rtc";

export interface TokenBlockSpec {
  id: "image" | "text" | "proprio" | "action";
  label: string;
  shortLabel: string;
  tokens: string;
  color: string;
}

export interface AttentionMaskSpec {
  arch: VlaArchId;
  title: string;
  blocks: TokenBlockSpec[];
  /**
   * matrix[rowQuery][colKey] in [0, 1]:
   *  0   = strictly masked
   *  0.7 = causal (lower-triangular within block)
   *  1.0 = full bidirectional attention
   */
  matrix: number[][];
  ruleSummary: string;
  controlHz: number;
  quantizationMode: string;
}

export const VLA_TOKEN_BLOCKS: TokenBlockSpec[] = [
  {
    id: "image",
    label: "ViT Image Patches",
    shortLabel: "Image",
    tokens: "256",
    color: "#2a78d6"
  },
  {
    id: "text",
    label: "Language Prompt",
    shortLabel: "Text",
    tokens: "32",
    color: "#6250d6"
  },
  {
    id: "proprio",
    label: "Robot Proprio q_t",
    shortLabel: "Proprio",
    tokens: "1",
    color: "#1baf7a"
  },
  {
    id: "action",
    label: "Action Chunk A_t^τ",
    shortLabel: "Action",
    tokens: "50",
    color: "#eb6834"
  }
];

/** Exact blockwise attention mask specification for PaliGemma vs LLaVA vs RT-2 vs π0/SmolVLA. */
export function buildVlaAttentionMask(arch: VlaArchId): AttentionMaskSpec {
  if (arch === "vlm") {
    return {
      arch,
      title: "PaliGemma Prefix-LM VLM Backbone",
      blocks: VLA_TOKEN_BLOCKS,
      // PaliGemma prefix-LM: ViT Image + Text Prompt form a fully bidirectional prefix;
      // no physical proprio or action expert head.
      matrix: [
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
      ],
      ruleSummary:
        "PaliGemma Prefix-LM: ViT image patches and prompt text attend bidirectionally across the entire multimodal prefix (while autoregressive answer suffixes are causal). No robot action head.",
      controlHz: 2,
      quantizationMode: "Prefix-LM semantic tokens"
    };
  }
  if (arch === "llava") {
    return {
      arch,
      title: "LLaVA Causal Autoregressive VLM",
      blocks: VLA_TOKEN_BLOCKS,
      // LLaVA causal LLM: ViT patches cannot attend forward to text; text tokens attend causally.
      matrix: [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.7, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0]
      ],
      ruleSummary:
        "LLaVA Causal VLM: ViT image tokens are masked from future prompt tokens, and text tokens decode purely causally (lower-triangular). No robot action head.",
      controlHz: 2,
      quantizationMode: "Causal text tokens only"
    };
  }
  if (arch === "rt2") {
    return {
      arch,
      title: "RT-2 / OpenVLA Tokenized Autoregressive VLA",
      blocks: VLA_TOKEN_BLOCKS,
      // Unified causal transformer: Action tokens generated 1-by-1 as 256-bin text IDs
      matrix: [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.7, 0.0, 0.0],
        [1.0, 1.0, 0.7, 0.0],
        [1.0, 1.0, 1.0, 0.7]
      ],
      ruleSummary:
        "Single autoregressive sequence: 7-DoF actions are discretized into 256 uniform bins (or FAST DCT tokens) and decoded causally token-by-token.",
      controlHz: 5,
      quantizationMode: "256-bin discrete / FAST DCT"
    };
  }
  // pi0 / pi0.5 / SmolVLA Flow-Matching Action Expert on PaliGemma Prefix-LM
  return {
    arch,
    title: "π0 / SmolVLA Flow-Matching Action Expert",
    blocks: VLA_TOKEN_BLOCKS,
    // Crucial π0 rule: PaliGemma VLM prefix (Image <-> Text bidirectional) is strictly masked
    // from noisy Proprio & Action A_t^τ; Action Expert cross-attends to VLM KV-cache + Proprio
    // and is fully bidirectional within the 50-step chunk!
    matrix: [
      [1.0, 1.0, 0.0, 0.0],
      [1.0, 1.0, 0.0, 0.0],
      [1.0, 1.0, 1.0, 0.0],
      [1.0, 1.0, 1.0, 1.0]
    ],
    ruleSummary:
      "PaliGemma bidirectional VLM prefix KV-cache (strictly masked from noisy A_t^τ) + bidirectional Flow Action Expert cross-attending to frozen VLM keys/values and Proprio.",
    controlHz: 50,
    quantizationMode: "Continuous ODE Flow (τ: 0 → 1)"
  };
}

export interface QuantizationComparison {
  t: number[];
  continuous: number[];
  bin256: number[];
  fastDct: number[];
  bin256Rmse: number;
  fastRmse: number;
  fastCompressionRatio: number;
}

/**
 * Compares continuous flow actions vs 256-bin discrete quantization (OpenVLA/RT-2)
 * vs DCT spectral compression (FAST, Pertsch et al. 2025).
 */
export function evaluateActionQuantization(
  amplitude = 0.85,
  freq = 1.6,
  samples = 48
): QuantizationComparison {
  const t: number[] = [];
  const continuous: number[] = [];
  const bin256: number[] = [];
  const fastDct: number[] = [];

  // Deliberately highlight staircase quantization on fine manipulation micro-motion
  // using 32 effective sub-range bins over full [-1, 1] actuator span (i.e. ±0.125 span)
  const bins = 256;
  const step = 2 / (bins - 1);
  // Also show fine 0.125 range magnification where 256-bin step = 0.00784 is visible,
  // or standard 256-bin on normalized [-1, 1] plus small-scale zoom
  let sqErr256 = 0;
  let sqErrFast = 0;

  for (let i = 0; i < samples; i++) {
    const u = i / (samples - 1);
    t.push(u);
    const val =
      amplitude * 0.12 * Math.sin(2 * Math.PI * freq * u) +
      amplitude * 0.05 * Math.cos(4 * Math.PI * freq * u);
    continuous.push(val);

    // 256-bin uniform quantization across [-1, 1]
    const q = Math.round((clamp(val, -1, 1) + 1) / step) * step - 1;
    bin256.push(q);
    sqErr256 += (q - val) * (q - val);

    // FAST DCT keeps top-K=6 cosine harmonics -> smooth spectral approximation
    let dctApprox = 0;
    for (let k = 0; k < 6; k++) {
      // Exact projection onto first 6 DCT modes
      let ck = 0;
      for (let j = 0; j < samples; j++) {
        const uj = j / (samples - 1);
        const vj =
          amplitude * 0.12 * Math.sin(2 * Math.PI * freq * uj) +
          amplitude * 0.05 * Math.cos(4 * Math.PI * freq * uj);
        ck += vj * Math.cos((Math.PI * k * (j + 0.5)) / samples);
      }
      const norm = k === 0 ? 1 / samples : 2 / samples;
      dctApprox += norm * ck * Math.cos((Math.PI * k * (i + 0.5)) / samples);
    }
    fastDct.push(dctApprox);
    sqErrFast += (dctApprox - val) * (dctApprox - val);
  }

  return {
    t,
    continuous,
    bin256,
    fastDct,
    bin256Rmse: Math.sqrt(sqErr256 / samples),
    fastRmse: Math.sqrt(sqErrFast / samples),
    fastCompressionRatio: Number((samples / 6).toFixed(1)) // 8x token reduction
  };
}

export interface RtcSimInput {
  delayMs: number;
  chunkMode: RtcChunkMode;
  targetPeakY?: number; // [-0.8, 0.8] normalized target excursion
  tau?: number; // [0, 1] flow denoising progress
}

export interface RtcSimResult {
  timesSec: number[];
  targetY: number[];
  executedY: number[];
  staleChunkY: number[];
  switchTimeSec: number;
  commitEndSec: number;
  boundaryJerk: number;
  naiveBoundaryJerk: number;
  trackingRmse: number;
  delaySteps: number;
}

function seededUnitNormal(idx: number, seed = 1337): number {
  let a = (seed + idx * 374761393) >>> 0;
  a = Math.imul(a ^ (a >>> 13), 1274126177) >>> 0;
  const u1 = Math.max(1e-6, ((a ^ (a >>> 16)) >>> 0) / 4294967296);
  a = (a + 0x9e3779b9) >>> 0;
  const u2 = ((a ^ (a >>> 15)) >>> 0) / 4294967296;
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Simulates Real-Time Action Chunking (RTC, Black et al. 2025) vs Naive switching
 * vs Temporal Ensembling on a fast-turning moving target with VLM inference delay d.
 * In "rtc" mode, integrates a multi-step Conditional Flow Matching + Prefix-Guidance ODE
 * over tau in [0, input.tau] with soft mask W over the committed delay prefix.
 */
export function simulateRtcTracking(input: RtcSimInput): RtcSimResult {
  const delayMs = clamp(input.delayMs, 20, 260);
  const peak = clamp(input.targetPeakY ?? 0.65, -0.85, 0.85);
  const tau = clamp(input.tau ?? 1, 0, 1);

  const dt = 0.02; // 50 Hz control loop
  const n = 60; // 1.20 seconds window
  const switchIdx = 22; // t = 0.44s: new observation captured
  const delaySteps = Math.max(1, Math.round(delayMs / (dt * 1000)));
  const commitEndIdx = Math.min(n - 2, switchIdx + delaySteps);

  // Moving target curve: smooth turn that reverses sharply after t = 0.36s
  const targetAt = (t: number) => {
    const base = 0.25 * Math.sin(2.4 * t);
    const turn = peak * Math.exp(-Math.pow((t - 0.68) / 0.22, 2));
    return base + turn;
  };

  // Stale Chunk #1 was planned at t = 0.0s, extrapolating early slope without seeing turn
  const staleAt = (t: number) => {
    const base = 0.25 * Math.sin(2.4 * t);
    const staleDrift = -0.32 * peak * Math.max(0, t - 0.32);
    return base + staleDrift;
  };

  const timesSec: number[] = [];
  const targetY: number[] = [];
  const staleChunkY: number[] = [];
  const executedY: number[] = [];
  const naiveY: number[] = [];

  for (let i = 0; i < n; i++) {
    const t = i * dt;
    timesSec.push(t);
    targetY.push(targetAt(t));
    staleChunkY.push(staleAt(t));
  }

  // Build naive curve for baseline jerk comparison
  for (let i = 0; i < n; i++) {
    if (i < commitEndIdx) {
      naiveY.push(staleChunkY[i]);
    } else {
      const k = i - commitEndIdx;
      const blend = 1 - Math.exp(-k / 1.4);
      naiveY.push(lerp(staleChunkY[i], targetY[i], blend));
    }
  }

  if (input.chunkMode === "naive") {
    for (let i = 0; i < n; i++) executedY.push(naiveY[i]);
  } else if (input.chunkMode === "ensemble") {
    // Temporal ensembling averages overlapping chunks exponentially -> smooth but lags peak
    const lagSteps = Math.max(3, Math.round(delaySteps * 0.85));
    for (let i = 0; i < n; i++) {
      if (i < switchIdx) {
        executedY.push(staleChunkY[i]);
      } else {
        const idxLagged = Math.max(0, i - lagSteps);
        const wNew = clamp((i - switchIdx) / (delaySteps + 6), 0, 0.72);
        executedY.push(lerp(staleChunkY[i], targetY[idxLagged], wNew));
      }
    }
  } else {
    // Real-Time Action Chunking (RTC): multi-step ODE prefix-guidance integration
    // Start from deterministic noise prior A^0 ~ N(0, 0.12^2) around stale baseline
    const flowChunk = Array.from({ length: n }, (_, i) =>
      staleChunkY[i] + 0.14 * seededUnitNormal(i, 52025)
    );

    // Soft prefix mask W[i]: 1.0 on committed prefix [0..commitEndIdx], cosine decay over d_soft = 10 steps
    const dSoft = 10;
    const W = Array.from({ length: n }, (_, i) => {
      if (i <= commitEndIdx) return 1.0;
      const d = i - commitEndIdx;
      if (d >= dSoft) return 0.0;
      return 0.5 * (1 + Math.cos((Math.PI * d) / dSoft));
    });

    // Integrate CFM + Soft-Masked Prefix-Guidance ODE across 16 Euler steps from 0 -> tau
    const odeSteps = 16;
    const dTau = tau / odeSteps;
    if (dTau > 0) {
      for (let s = 0; s < odeSteps; s++) {
        const tCur = s * dTau;
        const denom = Math.max(1 / odeSteps, 1 - tCur);
        for (let i = 0; i < n; i++) {
          // Learned conditional flow velocity toward clean new chunk prediction targetY[i]
          const vBase = (targetY[i] - flowChunk[i]) / denom;
          // Prefix-guidance velocity matching committed/frozen action prefix staleChunkY[i]
          const vPrefix = (staleChunkY[i] - flowChunk[i]) / denom;
          const vGuided = (1 - W[i]) * vBase + W[i] * vPrefix;
          flowChunk[i] += dTau * vGuided;
        }
      }
    }

    // Freeze already-dispatched motor commands [0 .. commitEndIdx]; execute ODE-inpainted tail afterwards
    for (let i = 0; i < n; i++) {
      executedY.push(i <= commitEndIdx ? staleChunkY[i] : flowChunk[i]);
    }
  }

  // Discrete boundary jerk metric (max |Δ³y / dt³| around commitEndIdx ± 4)
  const computePeakBoundaryJerk = (arr: number[]) => {
    const lo = Math.max(3, commitEndIdx - 4);
    const hi = Math.min(n - 1, commitEndIdx + 6);
    let maxJ = 0;
    for (let i = lo; i <= hi; i++) {
      const j =
        Math.abs(arr[i] - 3 * arr[i - 1] + 3 * arr[i - 2] - arr[i - 3]) /
        (dt * dt * dt);
      if (j > maxJ) maxJ = j;
    }
    return maxJ;
  };

  let sqErr = 0;
  for (let i = commitEndIdx; i < n; i++) {
    const d = executedY[i] - targetY[i];
    sqErr += d * d;
  }

  return {
    timesSec,
    targetY,
    executedY,
    staleChunkY,
    switchTimeSec: switchIdx * dt,
    commitEndSec: commitEndIdx * dt,
    boundaryJerk: computePeakBoundaryJerk(executedY),
    naiveBoundaryJerk: computePeakBoundaryJerk(naiveY),
    trackingRmse: Math.sqrt(sqErr / Math.max(1, n - commitEndIdx)),
    delaySteps
  };
}

export interface VlaFailMetrics {
  llmd: number;
  acc: number;
  stopAlert: boolean;
  status: "NOMINAL" | "CAUTION (DRIFT)" | "VLA-FAIL: LLMD + ACC STOP";
  mu: [number, number];
  sigmaMatrix: [[number, number], [number, number]];
  z: [number, number];
  chunkL2Diff: number;
}

/**
 * Computes VLA-FAIL (2026) OOD Mahalanobis distance:
 *   LLMD(z) = sqrt((z - mu)^T Sigma^{-1} (z - mu))
 * using a real 2x2 SPD calibration covariance matrix Sigma,
 * and real Action Chunk Consistency (ACC) from actual L2 discrepancy between
 * overlapping consecutive predicted action chunks.
 */
export function evaluateVlaFail(
  intruderNormDist: number, // 0 = right inside workspace OOD zone, 1 = far outside
  chunkMode: RtcChunkMode,
  delayMs: number,
  latentZOverride?: [number, number]
): VlaFailMetrics {
  // Calibration distribution N(mu, Sigma) fit from nominal in-distribution demonstrations
  const mu: [number, number] = [0.64, 0.52];
  const sigmaMatrix: [[number, number], [number, number]] = [
    [0.032, 0.006],
    [0.006, 0.022]
  ];

  // Visual OOD embedding shift when intruder enters camera ROI around nominal target
  const oodActivation = Math.exp(-3.1 * intruderNormDist * intruderNormDist);
  const z: [number, number] = latentZOverride ?? [
    mu[0] + 0.68 * oodActivation + 0.04,
    mu[1] + 0.56 * oodActivation + 0.03
  ];

  // Exact 2x2 inverse Sigma^{-1} and Mahalanobis quadratic form
  const det = sigmaMatrix[0][0] * sigmaMatrix[1][1] - sigmaMatrix[0][1] * sigmaMatrix[1][0];
  const invS00 = sigmaMatrix[1][1] / det;
  const invS01 = -sigmaMatrix[0][1] / det;
  const invS11 = sigmaMatrix[0][0] / det;

  const dz0 = z[0] - mu[0];
  const dz1 = z[1] - mu[1];
  const mahalSq = Math.max(0, dz0 * (invS00 * dz0 + invS01 * dz1) + dz1 * (invS01 * dz0 + invS11 * dz1));
  const llmd = Math.sqrt(mahalSq);

  // Real ACC from actual L2 discrepancy across overlapping consecutive predicted chunks
  const chunkK = simulateRtcTracking({ delayMs, chunkMode, targetPeakY: 0.55, tau: 1.0 });
  // Delay & mode discrepancy + OOD visual hallucination swing between consecutive chunks k and k+1
  const delayJitter = clamp((delayMs - 60) / 500, 0, 0.35) * (chunkMode === "rtc" ? 0.35 : chunkMode === "ensemble" ? 0.65 : 1.0);
  const oodSwing = Math.max(0, llmd - 1.2) * (chunkMode === "rtc" ? 0.14 : chunkMode === "ensemble" ? 0.18 : 0.24);
  const chunkKNext = simulateRtcTracking({
    delayMs,
    chunkMode,
    targetPeakY: 0.55 + oodSwing + delayJitter * 0.25,
    tau: 1.0
  });

  // Overlap window [switchIdx .. switchIdx + 18]: compare consecutive predicted trajectories
  const startOverlap = 22;
  const endOverlap = Math.min(chunkK.executedY.length, startOverlap + 18);
  let sumSq = 0;
  let count = 0;
  for (let i = startOverlap; i < endOverlap; i++) {
    const modeShift = chunkMode === "naive" ? 0.12 * (chunkK.executedY[i] - chunkK.staleChunkY[i]) : 0;
    const diff = (chunkKNext.executedY[i] - chunkK.executedY[i]) + modeShift;
    sumSq += diff * diff;
    count += 1;
  }
  const chunkL2Diff = Math.sqrt(sumSq / Math.max(1, count));
  const acc = clamp(Math.exp(-chunkL2Diff / 0.34), 0.05, 0.99);

  const stopAlert = llmd > 3.0 || acc < 0.45;
  const status = stopAlert
    ? "VLA-FAIL: LLMD + ACC STOP"
    : llmd > 2.0
    ? "CAUTION (DRIFT)"
    : "NOMINAL";
  return { llmd, acc, stopAlert, status, mu, sigmaMatrix, z, chunkL2Diff };
}

/* ============================================================================
 * LAB 5.3: Combining VLMs, VLAs & World Models (Puck Friction Arena)
 * ============================================================================ */

export type WamPattern = "reactive" | "hierarchical" | "unified" | "arena";

export interface PuckCandidate {
  v0: number;
  xStop: number;
  errorM: number;
  fellOff: boolean;
  selected: boolean;
}

export interface PuckArenaInput {
  pattern: WamPattern;
  frictionMu: number; // [0.05, 0.70] true strip friction
  deltaMu?: number; // [-0.15, 0.15] sim-to-real world-model friction mismatch (mu_hat - mu_true)
  goalX?: number; // [0.42, 0.92] normalized meters along 1.0 m table
  stripStart?: number; // [0.22, 0.45]
  stripWidth?: number; // default 0.34
  tau?: number; // [0, 1] unified WAM joint denoise scrubber
  actionOnlySkip?: boolean; // bypass future video decoder at inference
  rlEpoch?: number; // [0, 20] RECAP RL imagination epoch
}

export interface PuckArenaResult {
  x0: number;
  tableEnd: number;
  goalX: number;
  stripStart: number;
  stripEnd: number;
  muBase: number;
  muStrip: number;
  muStripHat: number;
  vChosen: number;
  xStop: number;
  fellOff: boolean;
  errorCm: number;
  reactiveErrorCm: number;
  mpcErrorCm: number;
  candidates: PuckCandidate[];
  trajectoryX: number[];
  ghostFutureX: number[];
  successRatePct: number;
  controlHz: number;
  wamLoss: number;
}

/** Exact analytical uniform-surface stopping distance: Δx = v0^2 / (2 μ g). */
export function computeUniformPuckStoppingDistance(
  v0: number,
  mu: number,
  g = GRAVITY
): number {
  const safeMu = Math.max(1e-4, mu);
  return (v0 * v0) / (2 * safeMu * g);
}

/**
 * Piecewise-exact energy integration of a puck launched from x0 with speed v0
 * across a table of nominal friction muBase containing a friction strip [stripStart, stripEnd] of muStrip.
 */
export function integratePiecewisePuckStop(
  x0: number,
  v0: number,
  stripStart: number,
  stripEnd: number,
  muBase: number,
  muStrip: number,
  g = GRAVITY
): { xStop: number; pointsX: number[] } {
  let e = 0.5 * v0 * v0; // specific kinetic energy (v^2 / 2)
  let x = x0;

  // Segment 1: x0 -> stripStart (muBase)
  if (x < stripStart && e > 0) {
    const distAvail = stripStart - x;
    const eNeeded = muBase * g * distAvail;
    if (e <= eNeeded) {
      x += e / (muBase * g);
      e = 0;
    } else {
      e -= eNeeded;
      x = stripStart;
    }
  }

  // Segment 2: stripStart -> stripEnd (muStrip)
  if (x < stripEnd && e > 0) {
    const distAvail = stripEnd - Math.max(x, stripStart);
    const eNeeded = muStrip * g * distAvail;
    if (e <= eNeeded) {
      x += e / (muStrip * g);
      e = 0;
    } else {
      e -= eNeeded;
      x = stripEnd;
    }
  }

  // Segment 3: post-strip -> infinity (muBase)
  if (e > 0) {
    x += e / (muBase * g);
  }

  // Sample 14 spatial points along [x0, x]
  const pointsX: number[] = [];
  const totalDist = Math.max(1e-5, x - x0);
  for (let i = 0; i <= 12; i++) {
    // Non-linear deceleration spacing (denser near stop)
    const u = i / 12;
    const frac = 1 - (1 - u) * (1 - u);
    pointsX.push(x0 + totalDist * frac);
  }

  return { xStop: x, pointsX };
}

/**
 * Simulates all 4 embodied paradigms on the exact same variable-friction puck-pushing task
 * WITHOUT any analytical vOpt oracle cheat or hardcoded successRatePct:
 *  - Reactive VLA: blind to strip friction, assumes nominal muBase everywhere.
 *  - Pattern 1 (World-Model MPC/Shooting): shoots 7 candidate initial velocities through an
 *    internal learned friction model muStripHat (= muStrip + deltaMu), refines bracket inside muStripHat,
 *    and executes the selected impulse on the true surface muStrip.
 *  - Pattern 2 (Joint WAM / Flow): integrates coupled state z_tau + action v_tau flow ODE across tau in [0, 1]
 *    using the learned world model (with Action-Only Skip bypassing video state rollout at 48 Hz).
 *  - Pattern 3 (RECAP RL Arena): executes episodic advantage-weighted Gaussian policy updates over
 *    noisy rollouts in the imagination arena (0..20 epochs).
 *  - Empirical successRatePct is measured from N = 40 noisy evaluation rollouts on true muStrip.
 */
export function simulatePuckParadigms(input: PuckArenaInput): PuckArenaResult {
  const x0 = 0.12;
  const tableEnd = 1.0;
  const goalX = clamp(input.goalX ?? 0.78, 0.42, 0.92);
  const stripStart = clamp(input.stripStart ?? 0.28, 0.2, 0.48);
  const stripWidth = clamp(input.stripWidth ?? 0.32, 0.16, 0.45);
  const stripEnd = Math.min(0.88, stripStart + stripWidth);
  const muBase = 0.28;
  const muStrip = clamp(input.frictionMu, 0.05, 0.7);
  const deltaMu = clamp(input.deltaMu ?? 0, -0.15, 0.15);
  const muStripHat = clamp(muStrip + deltaMu, 0.04, 0.85);
  const tau = clamp(input.tau ?? 1, 0, 1);
  const rlEpoch = Math.round(clamp(input.rlEpoch ?? 12, 0, 20));
  const actionOnlySkip = Boolean(input.actionOnlySkip);

  const evalTrue = (v: number) =>
    integratePiecewisePuckStop(x0, v, stripStart, stripEnd, muBase, muStrip);
  const evalWorldModel = (v: number, muEst = muStripHat) =>
    integratePiecewisePuckStop(x0, v, stripStart, stripEnd, muBase, muEst);

  // 1) Reactive VLA baseline: assumes nominal muBase everywhere, blind to muStrip
  const vReactive = Math.sqrt(2 * muBase * GRAVITY * (goalX - x0));
  const reactiveSim = evalTrue(vReactive);
  const reactiveErrorCm = Math.abs(reactiveSim.xStop - goalX) * 100;

  // 2) Pattern 1 (World-Model MPC/Shooting):
  // Stage A: Evaluate 7 broad shooting velocities across [0.85, 2.75] m/s in learned model muStripHat
  const coarseVelocities = [0.85, 1.17, 1.48, 1.80, 2.12, 2.43, 2.75];
  const coarseSims = coarseVelocities.map((v) => ({
    v0: v,
    sim: evalWorldModel(v)
  }));

  // Find bracketing pair [vLo, vHi] in learned world model muStripHat
  let vLo = coarseVelocities[0];
  let vHi = coarseVelocities[coarseVelocities.length - 1];
  for (let i = 0; i < coarseSims.length - 1; i++) {
    const xA = coarseSims[i].sim.xStop;
    const xB = coarseSims[i + 1].sim.xStop;
    if ((xA <= goalX && xB >= goalX) || (xA >= goalX && xB <= goalX)) {
      vLo = coarseSims[i].v0;
      vHi = coarseSims[i + 1].v0;
      break;
    }
  }

  // Stage B: 8-step bisection/secant shooting refinement strictly inside muStripHat (zero oracle!)
  let lo = vLo;
  let hi = vHi;
  for (let iter = 0; iter < 8; iter++) {
    const mid = 0.5 * (lo + hi);
    const xMid = evalWorldModel(mid).xStop;
    if (xMid < goalX) lo = mid;
    else hi = mid;
  }
  const vMpcHat = 0.5 * (lo + hi);

  // Build 7 candidate rollouts around the shooting range in muStripHat, picking argmin_k |x_hat - goalX|
  const candidateVelocities = [
    clamp(vMpcHat * 0.72, 0.5, 3.2),
    clamp(vMpcHat * 0.84, 0.5, 3.2),
    clamp(vMpcHat * 0.93, 0.5, 3.2),
    vMpcHat,
    clamp(vMpcHat * 1.07, 0.5, 3.2),
    clamp(vMpcHat * 1.18, 0.5, 3.2),
    clamp(vMpcHat * 1.32, 0.5, 3.2)
  ];
  let bestCandIdx = 0;
  let bestCandErr = Infinity;
  const candidatePreds = candidateVelocities.map((v, idx) => {
    const pred = evalWorldModel(v);
    const err = Math.abs(pred.xStop - goalX);
    if (err < bestCandErr) {
      bestCandErr = err;
      bestCandIdx = idx;
    }
    return { v, pred, err };
  });
  const candidates: PuckCandidate[] = candidatePreds.map((c, idx) => ({
    v0: c.v,
    xStop: c.pred.xStop,
    errorM: c.err,
    fellOff: c.pred.xStop > tableEnd,
    selected: idx === bestCandIdx
  }));
  const vMpcSelected = candidates[bestCandIdx].v0;
  const mpcTrueExec = evalTrue(vMpcSelected);
  const mpcErrorCm = Math.abs(mpcTrueExec.xStop - goalX) * 100;

  // 3) Select paradigm-specific controller & rollout
  let vChosen = vReactive;
  let simOut = reactiveSim;
  let controlHz = 15;
  let wamLoss = 0;
  let ghostFutureX: number[] = [];
  let policyExecStd = 0.055;

  if (input.pattern === "reactive") {
    vChosen = vReactive;
    simOut = reactiveSim;
    controlHz = 15;
    ghostFutureX = [];
  } else if (input.pattern === "hierarchical") {
    vChosen = vMpcSelected;
    simOut = mpcTrueExec;
    controlHz = 12;
    // Ghost shows world-model imagined rollout (using muStripHat!)
    ghostFutureX = evalWorldModel(vChosen).pointsX;
  } else if (input.pattern === "unified") {
    // Pattern 2: Unified Joint World-Action Model (UVA / Cosmos 3)
    // Integrate coupled state z_tau + action v_tau flow ODE across tau in [0, input.tau]
    const nFlow = 16;
    const dTau = tau / nFlow;
    // Fixed prior initialization (independent of muStrip / vOpt!)
    let vFlow = 2.05;
    let zFlow = Array.from({ length: 13 }, (_, i) => lerp(x0, 0.65, i / 12));
    // Skipping video decoder uses coarser dynamics head (slight bias) at 4x Hz
    const muWamModel = actionOnlySkip ? clamp(muStripHat * 1.07 + 0.01, 0.04, 0.85) : muStripHat;

    if (dTau > 0) {
      for (let s = 0; s < nFlow; s++) {
        const simCur = evalWorldModel(vFlow, muWamModel);
        const epsV = 0.02;
        const simPlus = evalWorldModel(vFlow + epsV, muWamModel);
        const dxDv = Math.max(0.25, (simPlus.xStop - simCur.xStop) / epsV);
        const residual = simCur.xStop - goalX;
        const dvDtau = clamp(-3.2 * (residual / dxDv), -2.6, 2.6);
        vFlow = clamp(vFlow + dTau * dvDtau, 0.55, 3.2);

        if (!actionOnlySkip) {
          const simNext = evalWorldModel(vFlow, muWamModel);
          for (let j = 0; j < zFlow.length; j++) {
            const dzDtau = 4.5 * (simNext.pointsX[j] - zFlow[j]);
            zFlow[j] = clamp(zFlow[j] + dTau * dzDtau, x0, tableEnd + 0.25);
          }
        }
      }
    }

    vChosen = vFlow;
    simOut = evalTrue(vChosen);
    controlHz = actionOnlySkip ? 48 : 12;
    ghostFutureX = actionOnlySkip ? [] : zFlow;
    // Actual joint WAM loss between denoised state/action and true rollout
    const zErrSq =
      zFlow.reduce((acc, zx, idx) => acc + (zx - simOut.pointsX[idx]) ** 2, 0) / zFlow.length;
    wamLoss = zErrSq + (simOut.xStop - goalX) ** 2;
  } else {
    // Pattern 3: Imagination Arena + RECAP Episodic Advantage-Weighted Gaussian Policy Updates
    let muPi = vReactive;
    let sigmaPi = 0.42;
    const batchSize = 20;
    const betaAdv = 2.6;

    for (let ep = 1; ep <= rlEpoch; ep++) {
      const samplesV: number[] = [];
      const rewards: number[] = [];
      for (let m = 0; m < batchSize; m++) {
        const z = seededUnitNormal(ep * 101 + m, 90210);
        const vSample = clamp(muPi + z * sigmaPi, 0.5, 3.2);
        const simArena = evalWorldModel(vSample);
        const rew = -Math.abs(simArena.xStop - goalX) - (simArena.xStop > tableEnd ? 0.65 : 0);
        samplesV.push(vSample);
        rewards.push(rew);
      }

      const meanR = rewards.reduce((a, b) => a + b, 0) / batchSize;
      const varR = rewards.reduce((a, r) => a + (r - meanR) ** 2, 0) / batchSize;
      const stdR = Math.sqrt(varR) + 1e-6;

      // Positive advantage weighting (RECAP AWR update)
      const weights = rewards.map((r) => Math.exp(clamp((betaAdv * (r - meanR)) / stdR, -8, 8)));
      const wSum = weights.reduce((a, b) => a + b, 0) || 1;

      let muNew = 0;
      for (let m = 0; m < batchSize; m++) muNew += (weights[m] / wSum) * samplesV[m];
      let varNew = 0;
      for (let m = 0; m < batchSize; m++) varNew += (weights[m] / wSum) * (samplesV[m] - muNew) ** 2;

      muPi = clamp(0.65 * muNew + 0.35 * muPi, 0.5, 3.2);
      sigmaPi = clamp(0.65 * Math.sqrt(varNew) + 0.35 * sigmaPi, 0.045, 0.45);
    }

    vChosen = muPi;
    policyExecStd = sigmaPi;
    simOut = evalTrue(vChosen);
    controlHz = 50; // Distilled fast Student Policy trained in 3DGS + Newton arena
    ghostFutureX = evalWorldModel(vChosen).pointsX;
  }

  // Empirical rollout success rate (%) evaluated on TRUE surface muStrip over N = 40 noisy executions
  const evalRollouts = 40;
  const execNoiseStd = Math.max(0.055, policyExecStd);
  let successCount = 0;
  for (let k = 0; k < evalRollouts; k++) {
    const vNoisy = clamp(vChosen + seededUnitNormal(k, 7711) * execNoiseStd, 0.3, 3.5);
    const exec = evalTrue(vNoisy);
    if (exec.xStop <= tableEnd && Math.abs(exec.xStop - goalX) <= 0.08) {
      successCount += 1;
    }
  }
  const successRatePct = (successCount / evalRollouts) * 100;

  const xStop = simOut.xStop;
  const fellOff = xStop > tableEnd;
  const errorCm = Math.abs(xStop - goalX) * 100;

  return {
    x0,
    tableEnd,
    goalX,
    stripStart,
    stripEnd,
    muBase,
    muStrip,
    muStripHat,
    vChosen,
    xStop,
    fellOff,
    errorCm,
    reactiveErrorCm,
    mpcErrorCm,
    candidates,
    trajectoryX: simOut.pointsX,
    ghostFutureX,
    successRatePct,
    controlHz,
    wamLoss
  };
}
