# Adversarial Remediation Progress Tracker (`86 -> 96` Labs)

Tracks execution of all fixes surfaced by the three Neon adversarial reviews across Waves A through F.

## Wave A: Platform Shell, Citations/Previews & Simulation Kernels
- [x] `src/types/lab.ts`: Add `PointerCtx.setParam`
- [x] `src/components/DraftingCanvas.tsx`: Add `onSetParam` prop and pass `setParam` into `PointerCtx`
- [x] `src/components/LabWorkspace.tsx`: Pass `onSetParam={setParam}` and fix `landscapeRail` safe-rect measurement
- [x] `src/styles/explorer.css`: Short landscape (`844x390`) dock/rail tuning + compact portrait (`375x667`) vertical uncrush
- [x] `src/components/canvasPrimitives.ts`: Compact `drawPanelFrame` header when `h < 120`
- [x] `src/sim/mlTheoryCore.ts` + test: Fix `M.4` `solveLowerTriangular` GP samples + add `computeSparseGpAndClassification` (`M.10`)
- [x] `src/sim/mlTheoryPartB.ts` + test: Fix `M.7` ensemble OOD epistemic variance + add `computeFactorAnalysisAndIca` (`M.6`)
- [x] `src/sim/genDiffusionCore.ts` + test: Add `D.2` flow-prior ELBO gain & `D.3` `computeDitPatchScaling`
- [x] `src/sim/discreteSamplingCore.ts` + test: Add `D.7` `computeNriDiscreteGraphSampling`
- [x] `src/sim/geomDynamicalCore.ts` + test: Add `G.3` Lorentz hyperboloid sheet & geodesic distance parity
- [x] `src/sim/dynamicalCausalSeqCore.ts` + test: Add `G.4` adjoint memory + augmented ODE crossing & `R.4` `computeParticleFilterSmcCorridor`
- [x] `src/sim/rlMetaLlmCore.ts` + test: Add `R.2` Actor-Critic traces & `L.1` Pre-LN/RMSNorm/SwiGLU metrics
- [x] `src/sim/llmSystemsArchCore.ts` + test: Add `L.3` CP/recompute/Ring-AR, `L.4` TTT-RNN, `L.5` hybrid ratio, `L.6` Roofline curve, `L.10` PEFT/QLoRA/Merging, `L.12` BPE/YaRN/ALiBi/Sink/MLA/Collapse, `L.13` Induction/ICL/FIM
- [x] `src/sim/spatialCvCore.ts` + test: Fix `V.1` DINOv2 per-prototype centering + add `V.5` `computeEpipolarFlowDepthPointmap` & `V.6` `computePointNetCenterPointMil`
- [x] `src/data/citations.ts` & `src/components/LabPreviewSvg.tsx`: Add missing citations & SVG preview kinds
- [x] Verify Wave A unit tests, typecheck, and commit

## Wave B: `F1` Statistical ML Theory (`M.1`–`M.10`, `8 -> 10` Labs)
- [ ] `M.1` `bayes-decision-kl-divergence`
- [ ] `M.2` `gaussian-precision-exponential-family`
- [ ] `M.3` `bias-variance-evidence-laplace`
- [ ] `M.4` `kernels-svm-duality-ard-gp`
- [ ] `M.5` `graphical-models-dsep-belief-prop`
- [ ] `M.6` `em-variational-inference-ppca` (refocused: EM, PPCA, Factor Analysis & FastICA)
- [ ] `M.7` `mdn-bnn-bayes-by-backprop-ensembles`
- [ ] `M.8` `contrastive-infonce-adversarial-pgd` (refocused: InfoNCE Alignment & Uniformity)
- [ ] `M.9` `adversarial-geometry-fgsm-pgd-robustness` (new split)
- [ ] `M.10` `variational-inference-ep-sparse-gp` (new split + Sparse GP & GPC)
- [ ] Register in `index.ts`, `registry.ts`, `curriculum.ts`, `content.test.ts` & commit Wave B

## Wave C: `F2` Generative (`D.1`–`D.7`), `F3` Geometric (`G.1`–`G.5`), `F4` RL (`R.1`–`R.4`)
- [ ] `D.1` `mcmc-gibbs-hmc-ebm-langevin`
- [ ] `D.2` `vae-hierarchical-iwae-flow-priors`
- [ ] `D.3` `score-sdes-probability-flow-cfg-dit`
- [ ] `D.4` `autoregressive-masked-discrete-diffusion`
- [ ] `D.5` `gumbel-softmax-subset-graph-sampling`
- [ ] `D.6` `sinkhorn-birkhoff-ot-permutations`
- [ ] `D.7` `discrete-graph-sampling-nri-interaction-discovery` (new)
- [ ] `G.1` `group-convolutions-steerable-irreps`
- [ ] `G.2` `message-passing-gnn-spectral-oversmoothing`
- [ ] `G.3` `hyperbolic-poincare-lorentz-hierarchies`
- [ ] `G.4` `neural-odes-adjoint-sindy-discovery`
- [ ] `G.5` `causal-scm-interventions-citris`
- [ ] `R.1` `hmm-forward-backward-kalman-rts`
- [ ] `R.2` `mdp-bellman-td-gae-actor-critic`
- [ ] `R.3` `meta-learning-protonet-maml-bilevel`
- [ ] `R.4` `particle-filters-smc-multimodal-localization` (new)
- [ ] Register in `index.ts`, `registry.ts`, `curriculum.ts`, `content.test.ts` & commit Wave C

## Wave D: `P6` Foundation Models, Language & Reasoning (`L.1`–`L.13`, `9 -> 13` Labs)
- [ ] `L.1` `transformer-attention-rope-gqa-modern-decoder`
- [ ] `L.2` `chinchilla-scaling-laws-mup-emergence`
- [ ] `L.3` `distributed-5d-parallelism-zero-fsdp`
- [ ] `L.4` `subquadratic-ssm-mamba-deltanet-ttt`
- [ ] `L.5` `sparse-moe-routing-hybrids`
- [ ] `L.6` `llm-serving-paged-kv-speculative-peft-ptq` (refocused: Roofline, PagedAttention & SpecDec)
- [ ] `L.7` `rlhf-ppo-boltzmann-dpo-alignment`
- [ ] `L.8` `reasoning-rlvr-test-time-compute-adaptive-depth`
- [ ] `L.9` `multimodal-vlm-rag-agents-sae-interpretability` (refocused: ViT, RAG & ReAct)
- [ ] `L.10` `peft-lora-qlora-quantization-model-merging` (new)
- [ ] `L.11` `superposition-sparse-autoencoders-mechanistic-interp` (new)
- [ ] `L.12` `tokenization-bpe-long-context-yarn-data-collapse` (new)
- [ ] `L.13` `in-context-learning-induction-heads-fim-code` (new)
- [ ] Register in `index.ts`, `registry.ts`, `curriculum.ts`, `content.test.ts` & commit Wave D

## Wave E: `P7` Spatial CV (`V.1`–`V.6`, `4 -> 6` Labs) & Hardened Automated Audits
- [ ] `V.1` `detr-set-prediction-dinov2-open-vocab`
- [ ] `V.2` `potts-mask-sam-temporal-memory`
- [ ] `V.3` `lidar-sparse-conv-bev-occupancy-fusion`
- [ ] `V.4` `generative-perception-active-eig-world-eval`
- [ ] `V.5` `epipolar-geometry-optical-flow-monocular-depth-pointmaps` (new)
- [ ] `V.6` `pointnet-deep-sets-weakly-supervised-3d-masks` (new)
- [ ] Harden `src/data/__tests__/content.test.ts` (`96` labs + new lints)
- [ ] Harden `src/labs/__tests__/canvasLayoutAudit.test.ts` (4 viewports, all `view` options, handle-pill overlaps)
- [ ] Verify Wave E tests, build, and commit

## Wave F: Full 96-Lab Playwright E2E, Visual Check, `README.md`, Push & CI/Pages
- [ ] Update `e2e/explorer.spec.ts` for 96 labs, `375x667` & `844x390` checks, and drag-to-slider sync
- [ ] Update `README.md` (`96` labs across 12 pillars)
- [ ] Run `pnpm typecheck && pnpm test && pnpm build && pnpm test:e2e`
- [ ] Visually inspect desktop, mobile, landscape, and new-lab screenshots
- [ ] Run hygiene checks, commit, `git push origin main`, and confirm `CI` + `Deploy GitHub Pages` green + HTTP 200
