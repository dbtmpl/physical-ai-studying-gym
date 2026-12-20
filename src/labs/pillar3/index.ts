import type { LabDefinition } from "../../types/lab";
import { lab31ElastoplasticContact } from "./lab31ElastoplasticContact";
import { lab32ContactGradientWall } from "./lab32ContactGradientWall";
import { lab33DeformerCrashtral } from "./lab33DeformerCrashtral";
import { lab34MohrLocking } from "./lab34MohrLocking";
import { lab35ShellBucklingHinges } from "./lab35ShellBucklingHinges";
import { lab36IntegratorsContactSolvers } from "./lab36IntegratorsContactSolvers";

export { lab31ElastoplasticContact } from "./lab31ElastoplasticContact";
export { lab32ContactGradientWall } from "./lab32ContactGradientWall";
export { lab33DeformerCrashtral } from "./lab33DeformerCrashtral";
export { lab34MohrLocking } from "./lab34MohrLocking";
export { lab35ShellBucklingHinges } from "./lab35ShellBucklingHinges";
export { lab36IntegratorsContactSolvers } from "./lab36IntegratorsContactSolvers";

export const PILLAR3_LABS: LabDefinition[] = [
  lab31ElastoplasticContact,
  lab32ContactGradientWall,
  lab33DeformerCrashtral,
  lab34MohrLocking,
  lab35ShellBucklingHinges,
  lab36IntegratorsContactSolvers
];
