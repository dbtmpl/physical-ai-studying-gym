---
description: First-principles explanation rubric, real-vs-artifact clarity rules, and style guardrails for Physical AI Studying Gym labs.
---

# Physical AI Studying Gym: Explanation & Pedagogy Guide

This file defines how every lab, intro slide, Concept Bridge, step prompt, `whyExplanation`, and mastery quiz in **Physical AI Studying Gym** must build intuition and understanding.

- **Gold-standard exemplars:**
  - [lab01Conservation.ts](src/labs/foundations/lab01Conservation.ts) (**Lab `0.1`: Conservation Laws & Leray Projection**)
  - [lab04PdeArchetypes.ts](src/labs/foundations/lab04PdeArchetypes.ts) (**Lab `0.4`: PDE Archetypes, Green's Functions & Multigrid**)

Whenever you author or revise explanatory prose in `src/labs/**`, `src/data/**`, or UI copy, apply every principle below.

---

## Eight First Principles for Building Explanations

### 1. Pair a Relatable Physical Hook With Explicit Visual Grounding
Every opening slide (`introPages[0]`) and every newly switched canvas view must do **both** jobs together:
1. Anchor the puzzle in tangible everyday physical intuition (squeezing a sealed plastic water bottle, plucking a pinned 1-meter guitar string, holding a gallon of milk at arm's length, walking a dark hallway counting paces, sliding a coaster across hidden ice).
2. Tell the reader plainly what is drawn **on this screen right now**: the domain, axes, arrows, colors, dashed vs. solid curves, and draggable handles.

> **Forbidden Slide-1 anti-pattern:** Never open Slide 1 with a dry UI table of contents listing hidden future panels full of undefined jargon (for example, `"This lab switches across three views: a 4x4 mask, 256-bin steps, and an OOD intruder"`). Equally, never open with an abstract metaphor that leaves the live plot on screen unexplained.

### 2. Zero Orphan Concepts (Define Every Term, Acronym, Symbol, and Axis on First Use)
Assume the reader is curious and intelligent but does **not** carry specialist CFD, FEM, Lie-algebra, control, or RL jargon in memory.
- On the first appearance of any technical term, acronym, mathematical operator, or solver name in a lab, immediately state in plain words: (a) what it represents, (b) why it arises here, and (c) how to read it on the canvas.
- Do not assume linear completion of earlier labs. If a later lab mentions `Mach 1`, `CFL`, `SDF`, `SE(3)`, `NFE`, or `Sobolev`, re-ground it in one brief intuitive clause on first use in that lab.

### 3. Separate Real-World Nature/Hardware Phenomena From Simulation, CAD, Estimator, and Neural Artifacts
Whenever a failure, leak, spike, drift, or oscillation appears, explicitly tell the reader which bucket it belongs to:

- **Real physical nature or hardware phenomena:**
  - Incompressible whirlpool circulation (`Γ`, zero volume leak)
  - Sonic throat choking and Rankine-Hugoniot shock entropy loss
  - Adverse-pressure boundary-layer stall
  - Thin-shell accordion folding and grazing-bounce trajectory cliffs
  - CMOS rolling-shutter scanline skew and stereo `z²/(fB)` depth noise
  - Cattaneo-Mindlin rim micro-slip and harmonic-drive Stribeck stiction

- **Computer discretization, file-translation, estimator, or neural-model artifacts:**
  - Unprojected simulation volume leaks `u*` and collocated `±p` pressure checkerboards
  - Forward/Backward Euler energy drift and explicit CFL blowup
  - Gibbs shock ringing and Q4 FEM shear/volumetric locking
  - Unfiltered SIMP corner-hinge checkerboards
  - Dirty-CAD open gaps, flipped normals, and `euclidean_knn` cross-gap jumps
  - Euler `±90°` gimbal-lock coordinate singularities (real aircraft never jam in 3D space)
  - VIO/SLAM internal *pose belief* drift (the drone never teleports; its belief drifts)
  - IK `1/σ_min` division-by-zero spikes
  - MSE multimodal averaging, RFF jitter ringing, and neural negative eddy viscosity `ν_t < 0`

### 4. Follow What -> Why -> How (Discovery Before Formalization)
Frame **What** is on screen and **Why** the puzzle is physically or practically interesting *before* introducing **How** the equation or algorithm resolves it.
- Let learners manipulate one focused handle or control to discover the mechanism visually first.
- Keep `step.body` focused on intuition and visual cause-and-effect; put dense multi-term LaTeX formulas inside `formalization.formula` and collapsible `diveDeeper` cards.

### 5. Build One Focal Idea Per Slide With Fluent Narrative Continuity
Treat each lab as one cohesive textbook chapter rather than disconnected flashcards:
- **4 to 7 `introPages`:** Each consecutive intro page must change the visual state (`presetPatch`, `visibleLayers`, `canvasStage`, or `camera`) and introduce **one** focal building block. Never dump diagnostic charts in `introPages` before introducing the solver they diagnose, and never show two or three unrelated panels on Slide 1.
- **Purpose and baseline first:** Slide 1 states *what real physical, engineering, or ML problem we are solving*, *what breaks naively*, and *what is drawn right now*. Every error metric or spectrum must say *error against what*.
- **Step-to-step handoffs and hypothesis goals:** Open Steps 2..N by linking what the learner just observed in the previous step to the next puzzle. In `step.body` explain how plotted curves relate; in `goal.prompt` state what insight the drag/slider tests; in `whyExplanation` first name *what problem or equation was just solved* before explaining *why* the shift occurred.
- **Concept Bridges (`step.bridgePages`):** Insert 1 to 2 visual Concept Bridge slides whenever switching representations, grid layouts, discretizations, diagnostic plots, or problem regimes (such as moving from an exact 1D Green's tent to iterative grid residual/FFT diagnostics, or from Euler gimbals to unit quaternions).

### 6. Pure-Physics Motivation First on Pure-Physics Labs
Pure-physics labs (`0.1, 0.4, 0.5, 0.7, 1.1, 1.4, 1.5, 1.6, 1.7, 2.1, 2.4, 3.1, 3.4, 3.5, 3.6, 4.1, 4.4, 4.5, 5.4`) motivate every puzzle from nature, physics, and engineering first (why physicists and engineers care even without AI). Never open them with a `"Why Physical AI Cares"` kicker or a `"Why AI..."` title.

### 7. Tradeoff Honesty, Rich Feedback & 5+ Mastery Checks
- When comparing two methods, explain the real engineering tradeoff honestly (for example, why collocated grids stay popular on curved unstructured meshes despite needing Rhie-Chow stabilization, whereas staggered MAC avoids checkerboards automatically at the cost of separate face arrays).
- Give every step a clear `whyExplanation` (explaining *why* the learner's action produced the observed shift) and a 1-sentence `takeaway`.
- Finish every lab with at least **5 four-option `masteryQuiz` checks** (`>= 3` distinct `correctIndex` values, non-spoiling first-attempt `hint`, and full `explanation`). Every mode, symbol, or term tested in a quiz must be prepared in the guided prose beforehand.

### 8. Pacing, Responsive Card Budget & Strict Typography Guardrails
- Keep `intro.body`, `bridge.body`, and `step.body` crisp and unhurried (**4 to 6 sentences, roughly 300 to 750 characters**) so floating cards explain every term clearly and scroll smoothly without overflow across desktop (`1440x900`), tablet (`1024x768`, `768x1024`), short landscape (`844x390`), and phones (`390x844`, `375x667`).
- **Zero em-dashes (`U+2014`) or disguised spaced dashes** (two hyphens surrounded by spaces, or an en-dash surrounded by spaces) anywhere in source files, lab prose, docs, or commit messages.
- **Zero leaked internal experiment/PR IDs** (`E003..E007`, `PR 1B`) or local filesystem paths.
- **Clean KaTeX boundaries:** Never nest `$...$` inside `**bold**` or `*italic*`. Prefer backticks or plain Unicode inside `body`, `callout`, and `whyExplanation`, and reserve display KaTeX for `formalization.formula`.

---

## Concrete Before / After Rewrite Examples

### Example A: Opening Hook + Visual Grounding
- **Before (dry UI table of contents full of undefined jargon):**
  > This lab switches across three views: a `4×4` token attention mask, a 1D joint-angle trajectory comparing 256-bin steps and the 160 ms seam, and a 2D latent feature cluster with an OOD intruder.
- **After (physical timing puzzle + visual orientation of what is on screen right now):**
  > A robot brain takes roughly 160 ms on a GPU to turn a camera frame and spoken task into a short motion plan (an action chunk), while joint motors run continuously at 50 Hz. On screen right now is a 1D joint-angle trajectory crossing that `160 ms` delay seam: black marks commands already dispatched to motors, while Real-Time Action Chunking (`RTC`) pins them and bends the new tail smoothly onward.

### Example B: Real Physics vs. Simulation Artifact
- **Before (blurs nature and solver error):**
  > Real water or air can develop mass leaks when tiny errors push fluid out of a spot, blowing up simulations.
- **After (explicit nature-vs-solver separation):**
  > In bulk real water or slow air (below Mach 0.3), mass and volume leaks never happen because internal pressure pushes back instantaneously so inflow equals outflow (`∇·u = 0`). The orange Fluid Source is an artificial numerical volume leak from an unprojected solver step `u*` before pressure correction runs.

### Example C: Concept Bridge Tradeoff Framing
- **Before (drops MAC vs. Collocated with no context or tradeoff):**
  > Switch Discretization to MAC Staggered to eliminate the red-blue checkerboard pressure defect.
- **After (links prior steps, defines both layouts, states tradeoff honestly):**
  > In Steps 1 and 2, we worked on a smooth sheet and separated an artificial leak from a real whirlpool. On a computer grid, a **collocated** layout stores pressure `p` and velocity `(u, v)` at cell centers (simpler on curved meshes, but wide central differences skip cell `i` and allow numerical `±p` checkerboards). A **staggered MAC** grid places `u` and `v` on cell walls so neighbors couple directly with zero checkerboards, at the cost of separate face arrays.

---

## Automated Verification Gate

After editing any lab prose or rule file, run:

```bash
pnpm typecheck && pnpm test && pnpm build && pnpm test:e2e
```

[content.test.ts](src/data/__tests__/content.test.ts) enforces intro counts (`4..7`), step/bridge/whyExplanation minimum lengths, `>= 5` four-option mastery quizzes with `>= 3` distinct `correctIndex` values, KaTeX compilation (and no `$...$` inside bold/italic or plain unparsed labels), pure-physics kicker/title rules, zero em-dashes or disguised spaced dashes (including `GEMINI.md` and `README.md`), zero Slide-1 multi-view TOC dumps, zero leaked `Module A/B/C`, `Mode A/B/C`, or internal experiment/PR IDs, zero raw `pbdl-book` repo slug mentions, and `<= 18`-char HUD labels.
