import type { LabDefinition } from "../../types/lab";
import { labM1DecisionKl } from "./labM1DecisionKl";
import { labM2GaussianExpFam } from "./labM2GaussianExpFam";
import { labM3EvidenceLaplace } from "./labM3EvidenceLaplace";
import { labM4KernelsSvmGp } from "./labM4KernelsSvmGp";

export {
  labM1DecisionKl,
  labM2GaussianExpFam,
  labM3EvidenceLaplace,
  labM4KernelsSvmGp
};

export const ML_THEORY_LABS: LabDefinition[] = [
  labM1DecisionKl,
  labM2GaussianExpFam,
  labM3EvidenceLaplace,
  labM4KernelsSvmGp
];
