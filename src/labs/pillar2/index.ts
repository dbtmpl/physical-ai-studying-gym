import type { LabDefinition } from "../../types/lab";
import { lab21BrepWinding } from "./lab21BrepWinding";
import { lab22AdversarialJacobians } from "./lab22AdversarialJacobians";
import { lab23AgenticCadGrpo } from "./lab23AgenticCadGrpo";
import { lab24SdfEikonalSimp } from "./lab24SdfEikonalSimp";
import { lab25ParetoBoOperators } from "./lab25ParetoBoOperators";
import { lab26ProbabilisticInverseSmdp } from "./lab26ProbabilisticInverseSmdp";

export {
  lab21BrepWinding,
  lab22AdversarialJacobians,
  lab23AgenticCadGrpo,
  lab24SdfEikonalSimp,
  lab25ParetoBoOperators,
  lab26ProbabilisticInverseSmdp
};

export const PILLAR2_LABS: LabDefinition[] = [
  lab21BrepWinding,
  lab22AdversarialJacobians,
  lab23AgenticCadGrpo,
  lab24SdfEikonalSimp,
  lab25ParetoBoOperators,
  lab26ProbabilisticInverseSmdp
];
