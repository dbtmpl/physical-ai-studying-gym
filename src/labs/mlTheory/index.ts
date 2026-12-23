import type { LabDefinition } from "../../types/lab";
import { labM1DecisionKl } from "./labM1DecisionKl";
import { labM2GaussianExpFam } from "./labM2GaussianExpFam";
import { labM3EvidenceLaplace } from "./labM3EvidenceLaplace";
import { labM4KernelsSvmGp } from "./labM4KernelsSvmGp";
import { labM5GraphicalModels } from "./labM5GraphicalModels";
import { labM6EmVariationalPpca } from "./labM6EmVariationalPpca";
import { labM7MdnBnnEnsembles } from "./labM7MdnBnnEnsembles";
import { labM8ContrastivePgd } from "./labM8ContrastivePgd";
import { labM9AdversarialFgsmPgd } from "./labM9AdversarialFgsmPgd";
import { labM10VariationalEpSparseGp } from "./labM10VariationalEpSparseGp";

export {
  labM1DecisionKl,
  labM2GaussianExpFam,
  labM3EvidenceLaplace,
  labM4KernelsSvmGp,
  labM5GraphicalModels,
  labM6EmVariationalPpca,
  labM7MdnBnnEnsembles,
  labM8ContrastivePgd,
  labM9AdversarialFgsmPgd,
  labM10VariationalEpSparseGp
};

export const ML_THEORY_LABS: LabDefinition[] = [
  labM1DecisionKl,
  labM2GaussianExpFam,
  labM3EvidenceLaplace,
  labM4KernelsSvmGp,
  labM5GraphicalModels,
  labM6EmVariationalPpca,
  labM7MdnBnnEnsembles,
  labM8ContrastivePgd,
  labM9AdversarialFgsmPgd,
  labM10VariationalEpSparseGp
];
