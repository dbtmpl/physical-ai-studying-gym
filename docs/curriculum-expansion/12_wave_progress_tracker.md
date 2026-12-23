# Curriculum Expansion Wave Progress Tracker

Tracks execution of the 12-Pillar Two-Tier Curriculum expansion (`51` existing labs + `35` net-new labs = `86` total labs).

## Stage 1: Corpus Reading & Inventory (Completed)
- [x] `00_existing_51_labs_inventory.md` generated programmatically from `ALL_LABS`
- [x] `01_uva_fomo_lectures_1_to_5.md` (UvA FoMo Lectures 1 to 5)
- [x] `02_uva_fomo_lectures_6_to_10.md` (UvA FoMo Lectures 6 to 10)
- [x] `03_uvadlc_dl1_adv_and_scaling.md` (UvADLC DL1 6 to 17 + JAX scaling)
- [x] `04_uvadlc_dl2_part1_geom_prob_bnn.md` (UvADLC DL2 Part 1)
- [x] `05_uvadlc_dl2_part2_dyn_sampling_causal_hpdl.md` (UvADLC DL2 Part 2)
- [x] `06_book2_llm_ch00_to_11.md` (LLM book Ch. 00 to 11)
- [x] `07_book2_llm_ch12_to_22.md` (LLM book Ch. 12 to 22)
- [x] `08_book3_cv_3d_and_world_models.md` (CV/3D/WM book Ch. 00 to 20, dummy footer trimmed)
- [x] `09_bishop_prml_ch01_to_08.md` (Bishop PRML Ch. 1 to 8)
- [x] `10_bishop_prml_ch09_to_14_and_appendices.md` (Bishop PRML Ch. 9 to 14 & App. D/E, dummy footer trimmed & LaTeX escapes repaired)
- [x] `11_master_curriculum_blueprint.md` (12-pillar architecture & 35 net-new lab specifications)
- [x] `12_wave_progress_tracker.md` (this tracker)

## Wave 0: Platform Infrastructure Upgrade (Completed)
- [x] Extend `PillarId` and `LabTag` in `src/types/lab.ts`
- [x] Upgrade `src/data/pillars.ts` (`tier`, `informsPillarIds`, 4 groups, `PILLAR_EDGES`)
- [x] Add inline `[Lab X.Y](#lab=slug)` link support in `src/components/Rich.tsx` & `src/styles/explorer.css`
- [x] Add `prerequisites` & `getInformsLabCodes` in `src/data/curriculum.ts`
- [x] Upgrade `src/components/OverviewMap.tsx` to responsive Two-Tier Constellation + horizontal mobile filter pills
- [x] Add 25 new SVG preview kinds in `src/components/LabPreviewSvg.tsx`
- [x] Add verified citations in `src/data/citations.ts`
- [x] Dynamic populated-pillar checks & inline lab-link checks in `src/data/__tests__/content.test.ts`

## Wave 1: `F1` ML Theory Part A (51 -> 55 Labs) (Completed)
- [x] Kernel `src/sim/mlTheoryCore.ts` + `src/sim/__tests__/mlTheoryCore.test.ts`
- [x] `M.1` `bayes-decision-kl-divergence`
- [x] `M.2` `gaussian-precision-exponential-family`
- [x] `M.3` `bias-variance-evidence-laplace`
- [x] `M.4` `kernels-svm-duality-ard-gp`
- [x] Wire `src/labs/mlTheory/index.ts`, `src/labs/registry.ts`, `src/data/curriculum.ts`
- [x] Verify `typecheck`, `test`, `build`, hygiene checks, hand back to Carbon

## Wave 2: `F1` ML Theory Part B (`55 -> 59` Labs) (Completed)
- [x] `M.5` `graphical-models-dsep-belief-prop`
- [x] `M.6` `em-variational-inference-ppca`
- [x] `M.7` `mdn-bnn-bayes-by-backprop-ensembles`
- [x] `M.8` `contrastive-infonce-adversarial-pgd`

## Wave 3: `F2` Generative & Diffusion Part A (`59 -> 62` Labs) (Completed)
- [x] `D.1` `mcmc-gibbs-hmc-ebm-langevin`
- [x] `D.2` `vae-hierarchical-iwae-flow-priors`
- [x] `D.3` `score-sdes-probability-flow-cfg-dit`

## Wave 4: `F2` Generative & Sampling Part B (`62 -> 65` Labs) (Completed)
- [x] `D.4` `autoregressive-masked-discrete-diffusion`
- [x] `D.5` `gumbel-softmax-subset-graph-sampling`
- [x] `D.6` `sinkhorn-birkhoff-ot-permutations`

## Wave 5A: `F3` Geometric Deep Learning (`65 -> 68` Labs) (Completed)
- [x] `G.1` `group-convolutions-steerable-irreps`
- [x] `G.2` `message-passing-gnn-spectral-oversmoothing`
- [x] `G.3` `hyperbolic-poincare-lorentz-hierarchies`

## Wave 5B: `F3` Dynamical/Causal & `F4` Sequential (`68 -> 71` Labs) (Completed)
- [x] `G.4` `neural-odes-adjoint-sindy-discovery`
- [x] `G.5` `causal-scm-interventions-citris`
- [x] `R.1` `hmm-forward-backward-kalman-rts`

## Wave 6: `F4` RL/Meta & `P6` LLM Foundations (`71 -> 75` Labs) (Completed)
- [x] `R.2` `mdp-bellman-td-gae-actor-critic`
- [x] `R.3` `meta-learning-protonet-maml-bilevel`
- [x] `L.1` `transformer-attention-rope-gqa-modern-decoder`
- [x] `L.2` `chinchilla-scaling-laws-mup-emergence`

## Wave 7: `P6` LLM Systems, SSMs, MoE & Serving (`75 -> 79` Labs) (Completed)
- [x] `L.3` `distributed-5d-parallelism-zero-fsdp`
- [x] `L.4` `subquadratic-ssm-mamba-deltanet-ttt`
- [x] `L.5` `sparse-moe-routing-hybrids`
- [x] `L.6` `llm-serving-paged-kv-speculative-peft-ptq`

## Wave 8: `P6` Alignment, Reasoning & Multimodal/Agents/SAEs (`79 -> 82` Labs) (Completed)
- [x] `L.7` `rlhf-ppo-boltzmann-dpo-alignment`
- [x] `L.8` `reasoning-rlvr-test-time-compute-adaptive-depth`
- [x] `L.9` `multimodal-vlm-rag-agents-sae-interpretability`

## Wave 9: `P7` Spatial CV & Final E2E/Deploy (`82 -> 86` Labs) (Completed)
- [x] `V.1` `detr-set-prediction-dinov2-open-vocab`
- [x] `V.2` `potts-mask-sam-temporal-memory`
- [x] `V.3` `lidar-sparse-conv-bev-occupancy-fusion`
- [x] `V.4` `generative-perception-active-eig-world-eval`
- [x] Update `e2e/explorer.spec.ts` for 86 labs & run full Playwright/visual audit
- [x] Commit, push to `main`, verify CI & GitHub Pages deployment
