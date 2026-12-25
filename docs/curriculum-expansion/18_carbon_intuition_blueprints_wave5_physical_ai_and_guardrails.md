# Wave 5 Carbon Intuition Blueprints: Physical AI Labs (0.1 to 5.7), L.3 MFU Fix & Permanent 96-Lab Guardrails

This blueprint documents the final zero-orphan intuitiveness overhaul for **Physical AI Studying Gym** (all 51 legacy Physical AI labs across Foundations `0.1` to `0.12` and Pillars `1` to `5`), the `L.3` communication scaling fix in `src/sim/llmSystemsArchCore.ts`, and the permanent 96-lab content guardrails in `src/data/__tests__/content.test.ts`.

## 1. L.3 Distributed 5D Parallelism Communication Scaling Fix

### Defect Found
In `src/sim/llmSystemsArchCore.ts`, `computeDistributed5dParallelism` estimated tensor-parallel bytes per token by dividing total model weights by `32` (`2 * (modelParamsB * 1e9 / 32) * 2`) and dividing by `tpDegree` even when `tpDegree === 1`. Real tensor parallelism All-Reduces **activations** of width `hiddenSize` (4 All-Reduces per transformer layer in forward + backward, factor `(tpDegree - 1) / tpDegree`), not full layer weights. That inflated `commOverheadPct` to the `95.0%` clamp and floored `estimatedMfu` at `5.0%` across every bandwidth slider setting.

### Fix Applied
- Tensor parallelism (active only when `tpDegree > 1`): `4 * ((tpDegree - 1) / tpDegree) * hiddenSize * 2` bytes per token across `seqLen * layersPerStage`.
- Data parallelism (active only when `dpDegree > 1`): `(totalParams * (zeroStage === 3 ? 4 : 2)) / (dpDegree * microbatchesM)` amortized across microbatches.
- Pipeline parallelism (active only when `ppDegree > 1`): `2 * seqLen * hiddenSize * 2` point-to-point activation transfers across stage boundaries.
- Context parallelism (active only when `cpDegree > 1`): unchanged ring KV block formula.

### Verified Curves (`modelParamsB=13, zeroStage=2, dp=2, tp=2, pp=4, cp=1, m=12, seqLen=4096`)
| Inter-Node BW | Comm Overhead | Estimated MFU |
| ---: | ---: | ---: |
| 50 GB/s | 46.4% | 26.6% |
| 100 GB/s | 30.2% | 34.6% |
| 200 GB/s | 17.8% | 40.8% |
| 250 GB/s | 14.8% | 42.3% |
| 300 GB/s | 12.6% | 43.3% |
| 400 GB/s | 9.8% | 44.8% |

Single-GPU baseline (`dp=1, tp=1, pp=1, cp=1`) now yields `commOverheadPct === 0`. Both `intro-5` and `step-5` in `src/labs/pillar6Llm/labL3Distributed5dZeroFsdp.ts` are updated to cite these live kernel numbers and drop the old `95.0% / 5.0%` disclaimer.

## 2. Hardened Audit Findings Across All 51 Physical AI Labs

Removing `LEGACY_PILLARS` from `src/data/__tests__/content.test.ts` surfaced exactly 12 hard lint violations:
1. `0.2` (`quiz-02-ot-coupling.options[0]`): leaked control key `sdeNoise`.
2. `0.3` (`quiz-03-ess-collapse.options[0]`): leaked control key `testShift`.
3. `1.12` (`intro-1-ellipse-mesh.body`): leaked control key `aspectRatio` (also verify `angleDeg`).
4. `2.1` (`brep-hierarchy`): inline `[@xu2024brepgen]`, `[@wu2021deepcad]` outside `diveDeeper`.
5. `2.2` (`sobolev-dino-gano`, `bridge-sobolev-to-trmm`): inline `[@czarnecki2017]`, `[@shapedino2026]`, `[@gano2026]`, `[@alexandrov1998]`.
6. `2.3` (`geom-fracture`, `two-tier-physics`, `kl-clip-evolution`): inline `[@cadrille2026]`, `[@son2026cad]`, `[@shao2024]`.
7. `2.5` (`matern-gp-ego`, `operator-permutation`): inline `[@jones1998ego]`, `[@rasmussen2006gp]`, `[@lu2021deeponet; @shapedino2026]`.
8. `3.6` (`wave-cfl-explicit.goal.prompt`): leaked control key `cflFactor`.

In addition, 39 Physical AI lab files had one or more slides below the Wave 5 prose-depth floor (`intro`/`step` < 350 chars, `bridge` < 340 chars, `whyExplanation` < 160 chars).

## 3. Parallel Worker Allocation (Zero-Orphan Prose Overhaul)

Every edited slide follows `GEMINI.md` Principle 2:
- Target `380` to `620` characters per expanded `intro`, `bridge`, or `step` body (minimum `360` chars across all slides), `>= 175` chars for expanded `whyExplanation` with word Jaccard `< 0.65` against `step.body`.
- Define every variable, subscript, acronym, and visual marker on first use.
- Preserve pure-physics Slide-1 framing on `0.1, 0.4, 0.5, 0.7, 1.1, 1.4, 1.5, 1.6, 1.7, 2.1, 2.4, 3.1, 3.4, 3.5, 3.6, 4.1, 4.4, 4.5, 5.4` (no "Why Physical AI Cares" kicker or "Why AI..." title on Slide 1).
- Zero em-dashes (`U+2014`), zero spaced double hyphens or en-dashes, zero `$` inside backtick code spans, zero nested `$...$` inside `**bold**` or `*italic*`, zero raw `\(...\)` or `\[...\]`, zero inline `[@cite]` outside `diveDeeper`, zero leaked camelCase control keys.
- Preserve all simulation logic, `controls`, `presets`, `goal.check`, `draw`, `getHandles`, `onDrag`, `getHud`, and `progressText` behavior.

### Worker 1: Foundations (8 files)
- `0.2` (`lab02FlowMatching.ts`): replace leaked `sdeNoise` with plain-language label.
- `0.3` (`lab03AdjointsConformal.ts`): replace leaked `testShift`; expand `step[3]` explaining Kish Effective Sample Size (ESS), conformal quantile `alpha`, and why `+infinity ABSTAIN` triggers under covariate shift.
- `0.4` (`lab04PdeArchetypes.ts`): pure physics; expand `step[2]` (Fourier decay rate, diffusion number `r`, explicit FTCS vs implicit Crank-Nicolson) and `step[3]` (CFL cone of dependence, Verlet 3-point stencil, energy blowup).
- `0.5` (`lab05SymplecticEquivariance.ts`): pure physics; expand `intro[3]`, `step[1]` (complex stability region `|R(z)| <= 1`), `step[2]` (SO(2) frame rotation equivariance vs coordinate-sensitive MLP), `step[3]` (RK4 damping vs symplectic Störmer-Verlet energy bound).
- `0.6` (`lab06SpectralBiasFourier.ts`): expand `intro[2]`, `step[1]` (RFF bandwidth `sigma` lifting high-`k` NTK speed), `step[2]` (Runge-Gibbs ringing from CAD jitter `delta`), `step[3]` (two-vane non-uniqueness and normal conditioning `n_Gamma`).
- `0.9` (`lab09GpuRooflineAoti.ts`): expand `intro[3]` previewing compute-bound vs memory-bound Roofline, neighbor-search sorting, SRAM attention, and launch-overhead elimination.
- `0.11` (`lab011ScaleInvariantHig.ts`): expand `step[2]` contrasting `1/sqrt(tau)` amplification in HIG Clamp against dead-mode zeroing in HIG Trunc.
- `0.12` (`lab012DiffPhysControlRl.ts`): expand `step[2]` explaining why splitting a 16-step Burgers rollout into OP sub-goals shortens adjoint legs and stabilizes CFE optimization.

### Worker 2: Pillar 1 CFD (10 files)
- `1.2` (`lab12NeuralOperators.ts`): expand `step[1]` defining centroid-bias arrow, early hash-kernel break, and symmetric radial sorting fix.
- `1.4` (`lab14AirfoilSeparation.ts`): pure physics; expand `step[2]` (Thwaites parameter `lambda_theta` crossing zero wall shear `Cf`) and `step[3]` (laminar detachment vs turbulent momentum mixing reducing wake pressure drag `Cd,p`).
- `1.5` (`lab15TurbomachineryChoking.ts`): pure physics; expand `step[2]` (Mollier entropy jump across standing shock vs shock sweeping out) and `step[3]` (stator/rotor velocity triangles, blade speed `U`, pressure/temperature ratios, isentropic efficiency).
- `1.6` (`lab16FvmFdmLbm.ts`): pure physics; expand `step[1]` (D2Q9 velocity set, BGK non-equilibrium shear), `step[2]` (Poiseuille body-force parabola and halfway bounce-back), `step[3]` (uniform 3D LBM cube scaling vs stretched FVM for wall `y+`).
- `1.7` (`lab17UpwindingFluxLimiters.ts`): pure physics; expand `step[2]` (TVD monotonicity, slope ratio `r`, Sweby limiter bounds comparing Minmod, van Leer, and Superbee).
- `1.8` (`lab18TurbulenceClosureNut.ts`): expand `step[1]` (Kolmogorov eddy scale `eta` driving DNS/WRLES/WMLES/RANS grid-cost exponents) and `step[3]` (SignedLog1p gradient weighting, upstream camber conditioning, realizability wall clamp).
- `1.9` (`lab19FrontierTreeOperators.ts`): expand `step[1]` (AB-UPT anchor count and attention beam weights) and `step[2]` (CAD jitter `||delta||`, Sobolev weight `gamma`, signed distance `|sdf_cad|` vs singular `1/r` dipole).
- `1.10` (`lab110LagrangianCconvDfsph.ts`): expand `step[0]` (soft EOS compressibility vs divergence-free SPH projection), `step[1]` (ball-query radius `R` remapped onto 4x4 kernel weights), and `why[1]`.
- `1.11` (`lab111AutoregStabilityAcdmMetrics.ts`): expand `step[0]` (teacher-forced error compounding vs unrolled horizon `M`), `step[1]` (Koopman damping vs ACDM conditional diffusion preserving spectrum), `step[2]` (spatial GAN frame flicker vs advected tempoGAN consistency).
- `1.12` (`lab112DiffusionGraphNetsBifurcation.ts`): remove leaked `aspectRatio` (and check `angleDeg`) from `intro[0]`; expand `step[0]` (Hopf wake bifurcation past `Re = 47`), `step[1]` (Marginal vs Global Joint `W_2` trap under independent GMM), `step[2]` (VGAE posterior collapse under high `beta_KL`), `step[3]` (curved DDPM vs straight Flow LDGN transport).

### Worker 3: Pillars 2 & 3 (9 files)
- `2.1` (`lab21BrepWinding.ts`): pure physics; remove inline cites from `brep-hierarchy` (move note to plain text / existing `diveDeeper`); expand `step[2]` (ray leak through CAD gap vs harmonic Generalized Winding Number `w(q)`) and `step[3]` (flipped-normal Voronoi wedge error vs exact GWN).
- `2.2` (`lab22AdversarialJacobians.ts`): remove inline cites from `sobolev-dino-gano` and `bridge-sobolev-to-trmm`; expand `step[1]` (misaligned Jacobian slopes corrugating airfoil shape) and `step[3]` (trust-region ratio `rho_k`, RBF repairs, conformal uncertainty band under shift).
- `2.3` (`lab23AgenticCadGrpo.ts`): remove inline cites from `geom-fracture`, `two-tier-physics`, `kl-clip-evolution`; keep all slides `>= 380` chars with zero-orphan definitions.
- `2.4` (`lab24SdfEikonalSimp.ts`): pure physics; expand `step[1]` (Euclidean k-NN cross-gap jump when thickness `t < Delta s` vs mesh-adjacency BFS), `step[2]` (Q4 bilinear hourglass/checkerboard modes in SIMP), `step[3]` (cone sensitivity filter restoring load ribs and volume-compliance tradeoff).
- `2.5` (`lab25ParetoBoOperators.ts`): remove inline cites from `matern-gp-ego` and `operator-permutation`; keep all slides `>= 380` chars with zero-orphan definitions.
- `2.6` (`lab26ProbabilisticInverseSmdp.ts`): expand `bridge[1.0]` (triangular affine coupling Jacobian in RealNVP), `step[1]` (alternating coupling masks warping both axes), `bridge[2.0]` (reverse-time denoising separating bimodal roots from invalid MSE mean), `step[2]` (sliding window steps and guidance strength `gamma`), `step[3]` (stochastic reverse SDE vs deterministic Probability Flow ODE sharing marginals).
- `3.2` (`lab32ContactGradientWall.ts`): expand `step[0]` defining grazing collision sensitivity cliffs and why corner-crossing flips contact-normal derivatives.
- `3.4` (`lab34MohrLocking.ts`): pure physics; expand `step[1]` (hydrostatic pressure shift `-p I` preserving Mohr circle radius and von Mises stress) and `step[3]` (volumetric locking as `nu -> 0.5` vs Selective Reduced Integration / B-bar).
- `3.6` (`lab36IntegratorsContactSolvers.ts`): pure physics; replace leaked `cflFactor` in `step(wave-cfl-explicit).goal.prompt` with plain-language slider label.

### Worker 4: Pillars 4 & 5 (12 files)
- `4.1` (`lab41Se3VioDrift.ts`): pure physics; expand `step[3]` explaining split-conformal quantile inflation `q_{1-alpha}` over Gaussian `2*sigma` ellipses for non-Gaussian safety braking.
- `4.2` (`lab42GaussianSplatting.ts`): expand `step[1]` (front-to-back EWA alpha blending and remaining transmittance `T(u)`) and `step[2]` (photometric-only 3DGS lacking mass/collision geometry).
- `4.3` (`lab43WorldModelsJepa.ts`): expand `step[2]` (constant-vector representation collapse in pixel-free predictors vs EMA stop-gradient stabilization).
- `4.4` (`lab44So3LieAlgebra.ts`): pure physics; expand `step[0]` (Euler pitch singularity collapsing roll onto yaw), `step[1]` (unit quaternion antipodal double cover `q` vs `-q` and SLERP shortest-arc flip), `step[2]` (flat `R^9` matrix gradient shear vs rigid `se(3)` Gauss-Newton update), `step[3]` (full kinematics synthesis).
- `4.5` (`lab45EkfFactorGraphSlam.ts`): pure physics; expand `step[1]` (innovation covariance `S`, Mahalanobis NIS statistic, chi-squared `5.99` gate blocking multipath outliers).
- `4.6` (`lab46TsdfNerf4dgs.ts`): expand `step[3]` summarizing complementary tradeoffs across TSDF, NeRF, and 4DGS for robotic collision, fine shape, and contact deformation.
- `4.7` (`lab47GenieTokenizersVicreg.ts`): expand `step[3]` explaining why naive MSE collapses particles to zero while VICReg variance-covariance loss restores unit spread around `gamma = 1.0`.
- `4.8` (`lab48SensorPhysicsSim2Real.ts`): expand `step[1]` (stereo depth uncertainty `sigma_z`, baseline `B`, and extrinsic angle drift) and `step[3]` (online Recursive Least-Squares parameter identification on `(1/m, c/m)`).
- `5.2` (`lab52VlmFlowVlaRtc.ts`): expand `step[2]` explaining action-chunk latency discontinuity and prefix-freezing flow inpainting in RTC.
- `5.3` (`lab53VlaWorldModels.ts`): expand `intro[1]`, `intro[3]`, `step[0]`, `step[1]` defining friction coefficients `mu_true`, `mu_hat`, bias `Delta mu`, reactive open-loop failure on ice, and shooting MPC ghost-ring rollouts.
- `5.4` (`lab54ManipulatorDynamicsIk.ts`): pure physics; expand `step[0]` (inertia matrix `M`, Coriolis term `C`, gravity `g`, computed-torque cancellation), `step[1]` (Jacobian singular-value velocity/force ellipsoids), `step[2]` (near-singular `1/sigma_min` spike vs Damped Least-Squares regularizer `lambda`).
- `5.6` (`lab56ActDiffusionLineage.ts`): expand `step[2]` explaining DDIM denoising of coherent action chunks and why global temporal self-attention preserves sharp trajectory reversals better than local 1D convolutions.

## 4. Permanent 96-Lab Guardrails (`src/data/__tests__/content.test.ts`)

1. Remove `LEGACY_PILLARS` and its `continue` skip so all 96 labs face identical checks for raw delimiters, inline `[@cite]` markers outside `diveDeeper`, `visibleControls` validity, distinct `whyExplanation` length and Jaccard similarity, and zero leaked camelCase control keys.
2. Add a dedicated Wave 5 prose-depth and backtick-`$` guardrail test across all 96 labs:
   - `introPages[k].body.trim().length >= 345`
   - `bridgePages[k].body.trim().length >= 340` and non-empty `kicker`
   - `steps[k].body.trim().length >= 345`
   - `(steps[k].whyExplanation ?? "").trim().length >= 160`
   - Zero `$` characters inside inline backtick spans (`` `[^`]+` ``) across every field returned by `collectLabTexts(lab)`.

## 5. Verification & Release Gate
- `pnpm typecheck` (0 errors)
- `pnpm test` (`31/31` files passing)
- `pnpm build` (clean production bundle)
- `pnpm test:e2e` (Playwright desktop/tablet/mobile sweep passing 100%)
- Repo-wide prose dash scan (`0` em-dashes, `0` spaced double hyphens or en-dashes in prose/docs)
- Commit, push `origin main`, wait for `CI` and `Deploy GitHub Pages`, verify live `HTTP/2 200`.
