# Carbon Zero-Orphan Intuition Blueprints: Wave 4 (Pillar 6B `L.8` to `L.13` & Pillar 7 `V.1` to `V.6`)

This document records the Wave 4 pedagogical blueprints, surgical simulation kernel fixes, and live-readout calibrations for the final 12 expansion labs in the Physical AI Studying Gym.

## 1. Typography & Quality Rules
- Zero em-dashes and zero spaced double hyphens or spaced en-dashes across prose, metadata, and docs.
- Zero nested dollar-delimited math inside bold or italic spans.
- Zero dollar signs inside backtick code spans (backticks render literally).
- Zero raw dollar math inside unparsed plain-text fields (titles, kickers, subtitles, control labels, preset labels and descriptions).
- Zero raw parenthesis/bracket LaTeX delimiters and zero inline citation markers outside `diveDeeper`.
- Zero leaked camelCase control keys in user-facing text; refer to controls only by their human UI labels.
- Textbook prose depth: every `introPages[k].body` in 380 to 650 chars, every `bridgePages[k].body` in 360 to 580 chars with crisp `kicker`, every `steps[k].body` in 380 to 640 chars, and every `whyExplanation` at least 175 chars with distinct wording (word-level Jaccard below 0.65 against `step.body`).

## 2. Surgical Simulation Kernel Fixes (`src/sim/spatialCvCore.ts`)
1. **Lab V.1 (`computeDetrDinoOpenVocab`, `nmsMissed`):** Replaced the non-1-to-1 ground-truth coverage loop (where a single surviving box on `GT1` could also satisfy `GT2` at `IoU >= 0.4`, masking the miss) with exact 1-to-1 unmatched ground-truth counting: `const nmsMissed = gtBoxes.length - matchedGt.size;`. At `crowdGap = 0.25`:
   - `nmsIouThresh = 0.55`: `kept = 2/6`, `nmsMissed = 0`, `nmsDuplicates = 0`.
   - `nmsIouThresh = 0.25`: `kept = 1/6`, `nmsMissed = 1`, `nmsDuplicates = 0`.
   - `nmsIouThresh = 0.75`: `kept = 4/6`, `nmsMissed = 0`, `nmsDuplicates = 2`.
2. **Lab V.6 (`clipConvexPolygon`, Sutherland-Hodgman edge intersection sign bug):** Fixed `/ -denom` to `/ denom` when solving `cross(b - a, p1 + t * dp - a) = 0`. Previously `rotatedRectIoU` returned `0.000` at 15, 30, and 45 deg and `1.100` (> 1.0) at 75 deg. Exact monotonic curve for the 4.4 m by 1.8 m vehicle:
   - `0 deg`: `1.0000` (100%)
   - `15 deg`: `0.7253` (73%)
   - `30 deg`: `0.5543` (55%)
   - `45 deg`: `0.4070` (41%)
   - `60 deg`: `0.3092` (31%)
   - `75 deg`: `0.2687` (27%)
   - `90 deg`: `0.257143` (26%, exact `3.24 / 12.60`)

## 3. Live-Readout Calibrations Verified Against Kernels
- **L.8 (`computeReasoningTestTimeAndAdaptiveDepth`):** At `p = 0.25, K = 16`, `Pass@K = 99.0%`. Adaptive depth halts at step 5 (`gamma = 0.45`), step 9 (`gamma = 0.68`), and step 16 (`gamma = 0.85`) under `epsilon = 0.05`.
- **L.9 (`computeMultimodalRagAgentsAndSae`):** `224/16` gives 196 visual tokens (`0.068M` attention pairs); `448/14` gives 1,024 visual tokens (`1.184M` pairs, over 17x higher). At `p = 0.85, v = 0.90, H = 8`, open-loop survival is `27.2%` while tool-verified ReAct survival is `75.0%`.
- **L.10 (`computePeftQloraAndModelMerging`):**
  - 70B memory ledger: Full BF16 = `1,050.2 GiB` (`130.4` weights + `130.4` grads + `782.3` FP32 Adam states + `7.2` activations), LoRA (`r = 16`) = `144.6 GiB`, QLoRA (`r = 16`) = `48.1 GiB` (`35.6` NF4 base + adapter, `7.1` adapter grads/Adam, `5.4` activations).
  - 4-bit quantization MSE with 12x activation outlier on channel 0: Uniform `INT4 = 0.326`, unscaled `NF4 = 0.166` (correcting prior prose that attributed `0.166` to uniform rounding), `AWQ (s = 3) = 0.046`.
- **L.11 (`computeMultimodalRagAgentsAndSae`):** `lambda = 0.04` yields `L0 = 1.88, MSE = 0.014, F1 = 62.3%` (ghost activations); `lambda = 0.32` yields `L0 = 0.85, MSE = 0.064, F1 = 74.1%` (sweet spot); `lambda = 0.68` yields `L0 = 0.44, MSE = 0.260, F1 = 54.3%` (shrinkage and dead latents).
- **L.12 (`computeTokenizationLongContextData`):** Fixed `Raw PPL` vs `BPB` direction in `intro-2` and `step-1.microCheck`. At 0 merges: `137` tokens, `1.00` bytes/token, `Raw PPL = 2.73`, `BPB = 1.45`. At 24 merges: `77` tokens, `1.78` bytes/token, `Raw PPL = 5.98`, `BPB = 1.45`. Coarser multi-byte tokens raise per-token perplexity because each token carries more bits of surprise while total document NLL and `BPB = 1.45` stay unchanged. At 32k context (4k trained): `RoPE = 31.5%`, `ALiBi = 53.3%`, `NTK = 84.6%`, `YaRN = 96.0%`; `Sink Error` falls from `1.22` to `0.02`; MLA achieves `6.3x` compression at ratio `0.15` (`7.5x` at `0.125`).
- **L.13 (`computeInContextInductionAndFim`):** `targetBProb` climbs from `30.3%` (`sharpness = 1.0`, entropy `1.58`) to `97.2%` (`5.0`) and `100.0%` (`9.0+`). FIM lifts context accuracy from `48%` (`36%` base pass, `83.2%` at 4 retries) to `91%` (`62%` base pass, `97.9%` at 4 retries).
- **V.1 (`computeDetrDinoOpenVocab`):** With `Centering ON` (`temp = 0.04`), entropy is `2.93 bits` (max prob `17.9%`); with `Centering OFF`, entropy collapses to `0.00 bits` (`100.0%`).
- **V.2 (`computePottsMaskSamMemory`):** Potts `lambda = 1.6` descends energy from `87.0` to `7.9` and raises IoU from `0.41` to `1.00`. SAM 1-click entropy is `1.58 bits` (`Sub-part 34.9%`, `Whole Object 36.7%`, `Full Background 28.4%`); adding a negative click collapses entropy to `0.13 bits` (`Sub-part 98.5%`).
- **V.3 (`computeSparseVoxelBevOccupancy`):** `depthSigma = 2.6 -> 0.6` lifts camera IoU `15.0% -> 26.1%`; `lidarFusionWeight = 0.85` at `sigma = 1.2` lifts fused IoU `26.1% -> 37.5%`. At `64^3` and `2.0%` surface occupancy, submanifold sparse 3D conv speedup is `144.2x`.
- **V.4 (`computeGenerativePerceptionEigWorldEval`):** Front angle `0 deg` yields `0.0 bits` EIG; rear `180 deg` yields `10.8 bits` (best angle `100 deg`). Policy A beats B open-loop (`0.94` vs `0.86`) yet faster drift (`0.085` vs `0.032`) reverses closed-loop rankings by `H = 6` (`A = 0.51 < B = 0.67`, CI `[0.11, 0.19]`) and widens at `H = 18, seeds = 32` (`A = 0.17 < B = 0.46`, CI `[0.26, 0.31]`).
- **V.5 (`computeEpipolarFlowDepthPointmap`):** At `B = 0.25 m`, triangulation error is `0.40 m` (`sigma = 0.41 m`); at `B = 1.50 m`, it falls to `0.06 m` (`sigma = 0.07 m`). Optical flow structure tensor: 1D edge `(1.745, 0.0)` vs 2D corner `(1.016, 0.517)`. MiDaS at scale `2.3x`, shift `4.0 m`: naive L1 `8.85 m` vs SSI `0.007 m`. DUSt3R Procrustes RMSE `< 0.01 m`.
- **V.6 (`computePointNetCenterPointMil`):** PointNet drift is `0.000` across all permutations while MLP drift exceeds `0.05`. BoxInst at `0.00` gives `44.4%` IoU (matching box fill); at `0.65` gives `100.0%` IoU.

## 4. Per-Lab Pedagogical Concept Chains

### Pillar 6B: Advanced LLMs (`src/labs/pillar6Llm/`)
- **L.8 (Reasoning, RLVR, TTC & Adaptive Depth):** Fixed forward compute problem -> rollout, base pass prob `p`, sample budget `K`, `Pass@K` -> ORM Best-of-N vs PRM 4-step beam search (`v`, `W`) -> RLVR deterministic rewards (avoiding L.7 reward hacking) and GRPO group normalization eliminating PPO critic -> recurrent latent depth (`gamma`, Banach fixed-point attractor `h*`) -> residual adaptive halting (`||h_{t+1} - h_t||_2 <= epsilon`).
- **L.9 (VLMs, RAG & ReAct Agents):** ViT patch mosaic `N = floor(R/P)^2` + text tokens -> quadratic attention wall `(N_vis + N_text)^2` -> RAG signed cosine similarity, gold vs distractor chunks, precision/recall, context dilution -> open-loop `p^H` compounding errors vs ReAct tool-verified retries -> internal feature link to L.11.
- **L.10 (Quantization, PEFT & Model Merging):** 70B HBM memory wall (`1,050.2 GiB` vs `80 GiB`) -> outlier activation channels amplifying uniform INT4 rounding error, NF4 Gaussian quantiles, AWQ equivalent scaling -> singular-value decay, LoRA low-rank `BA`, DoRA magnitude-direction decoupling, QLoRA double-quantized NF4, GaLore projected Adam -> task vectors, conflict angle, and TIES trim-elect-merge.
- **L.11 (Superposition, SAEs & Mechanistic Interp):** Polysemantic vs monosemantic neurons -> packing `M > D` sparse features as regular polytopes (`90 deg` orthogonal vs `72 deg` pentagon `cos 72 = 0.309`) -> overcomplete SAE expansion (`2.5x`, `4x`) -> `L0` active count vs `L1` proximal soft-thresholding (`lambda`: ghost activations vs sweet spot vs dead shrinkage) -> `L0`-MSE Pareto knee for causal activation steering.
- **L.12 (BPE, Long Context & Data Collapse):** Greedy BPE byte-pair merging & domain token fertility -> sequence compute savings vs vocabulary-dependent `Raw PPL` and invariant `BPB = 1.45` -> unscaled RoPE low-frequency phase aliasing past 4k trained window vs NTK, YaRN frequency-band ramp, ALiBi -> StreamingLLM token-0 Attention Sinks -> MLA compressed KV latent + decoupled RoPE key -> Muennighoff epoch saturation vs recursive synthetic model collapse (early tail erasure vs late variance decay).
- **L.13 (ICL, Induction Heads & FIM Code):** Zero-weight-update prompt learning puzzle -> why 1 causal layer cannot solve `[A, B, ..., A] -> B` -> Layer-1 Previous-Token Head + Layer-2 Induction Head K-composition & bilinear phase transition -> k-shot attention inner products as implicit gradient descent toward Ridge regression -> strict causal masking blind below cursor vs PSM FIM (`<PRE> p <SUF> s <MID> m`) and execution retry compounding.

### Pillar 7: Spatial Computer Vision (`src/labs/pillar7Cv/`)
- **V.1 (DETR, DINOv2 & CLIP):** Open-world perception + ViT global attention -> IoU, anchor proposals, crowded greedy NMS failure (`missed` vs `duplicates`) -> DETR parallel queries + exact 1-to-1 Hungarian matching (`2` targets + `2` background slots) -> DINOv2 EMA self-distillation centering vs entropy collapse -> CLIP shared unit-sphere cosine patch grounding.
- **V.2 (Potts/CRF, SAM & SAM 2 Memory):** Noisy pixelwise unary cost speckles -> pairwise Potts MRF smoothness penalty -> contrast-sensitive bilateral edge weights + 5-sweep ICM descent -> SAM single-click nested hierarchy ambiguity (`1.58 bits`) -> negative exclusion click Bayes update (`0.13 bits`, `98.5%`) -> SAM 2 streaming memory bank cross-attention across occlusions.
- **V.3 (LSS BEV & Sparse 3D Convs):** Perspective depth loss -> Lift-Splat-Shoot ray depth distribution (`depthSigma`) radial smear -> 360-deg LiDAR metric range & free-space ray clearing (`SE(3)` fused BEV) -> cubic `O(N^3)` dense 3D voxel MAC waste in empty air -> submanifold sparse 3D convs pinned strictly to active surfaces.
- **V.4 (Active EIG, Diffusion Depth & World-Model Eval):** Stalled passive camera behind occluder -> occupancy belief map entropy `H = 1 bit/cell` -> ray-cast Next-Best-View EIG across orbital angles -> Marigold stochastic diffusion depth ensembles exposing occlusion-edge epistemic variance -> open-loop vs closed-loop policy rank reversal from compounding drift -> paired bootstrap 95% confidence intervals shrinking with seed count.
- **V.5 (Epipolar, Optical Flow, MiDaS & DUSt3R):** Narrow stereo baseline amplifying pixel noise (`1/B`) -> Fundamental matrix `F`, epipolar lines, 8-point RANSAC -> brightness constancy, Lucas-Kanade structure tensor, 1D edge aperture problem vs 2D corner -> monocular scale-shift gauge ambiguity vs MiDaS SSI affine alignment -> DUSt3R shared-frame two-view 3D pointmaps with Sim(3) Horn quaternion Procrustes alignment.
- **V.6 (PointNet, CenterPoint & BoxInst):** Unordered point clouds (`N!`) breaking slot-bound flattened MLPs -> PointNet / Deep Sets shared MLP + symmetric max-pool (`0.000` drift + critical-point skeleton) -> axis-aligned 3D anchor yaw IoU cliff (`41%` at `45 deg`, `26%` at `90 deg`) vs isotropic CenterPoint Gaussian center peaks + continuous sin/cos heading -> BoxInst 1D row/col max-projection MIL (`44.4%`) + pairwise color-affinity smoothness carving empty corners (`100.0%`).
