import type { LabDefinition, PillarId } from "../types/lab";
import { FOUNDATIONS_LABS } from "./foundations/index.js";
import { ML_THEORY_LABS } from "./mlTheory/index.js";
import { GEN_DIFFUSION_LABS } from "./genDiffusion/index.js";
import { GEOM_DYNAMICAL_LABS } from "./geomDynamical/index.js";
import { RL_SEQUENTIAL_LABS } from "./rlSequential/index.js";
import { PILLAR1_LABS } from "./pillar1/index.js";
import { PILLAR2_LABS } from "./pillar2/index.js";
import { PILLAR3_LABS } from "./pillar3/index.js";
import { PILLAR4_LABS } from "./pillar4/index.js";
import { PILLAR5_LABS } from "./pillar5/index.js";
import { PILLAR6_LLM_LABS } from "./pillar6Llm/index.js";
import { PILLAR7_CV_LABS } from "./pillar7Cv/index.js";

export const ALL_LABS: LabDefinition[] = [
  ...FOUNDATIONS_LABS,
  ...ML_THEORY_LABS,
  ...GEN_DIFFUSION_LABS,
  ...GEOM_DYNAMICAL_LABS,
  ...RL_SEQUENTIAL_LABS,
  ...PILLAR1_LABS,
  ...PILLAR2_LABS,
  ...PILLAR3_LABS,
  ...PILLAR4_LABS,
  ...PILLAR5_LABS,
  ...PILLAR6_LLM_LABS,
  ...PILLAR7_CV_LABS
];

export function getLabBySlug(slug: string): LabDefinition | undefined {
  return ALL_LABS.find((lab) => lab.slug === slug);
}

export function getLabsByPillar(pillarId: PillarId): LabDefinition[] {
  return ALL_LABS.filter((lab) => lab.pillarId === pillarId);
}
