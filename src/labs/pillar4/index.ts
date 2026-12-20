import type { LabDefinition } from "../../types/lab";
import { lab41Se3VioDrift } from "./lab41Se3VioDrift";
import { lab42GaussianSplatting } from "./lab42GaussianSplatting";
import { lab43WorldModelsJepa } from "./lab43WorldModelsJepa";
import { lab44So3LieAlgebra } from "./lab44So3LieAlgebra";
import { lab45EkfFactorGraphSlam } from "./lab45EkfFactorGraphSlam";
import { lab46TsdfNerf4dgs } from "./lab46TsdfNerf4dgs";
import { lab47GenieTokenizersVicreg } from "./lab47GenieTokenizersVicreg";
import { lab48SensorPhysicsSim2Real } from "./lab48SensorPhysicsSim2Real";

export {
  lab41Se3VioDrift,
  lab42GaussianSplatting,
  lab43WorldModelsJepa,
  lab44So3LieAlgebra,
  lab45EkfFactorGraphSlam,
  lab46TsdfNerf4dgs,
  lab47GenieTokenizersVicreg,
  lab48SensorPhysicsSim2Real
};

export const PILLAR4_LABS: LabDefinition[] = [
  lab41Se3VioDrift,
  lab42GaussianSplatting,
  lab43WorldModelsJepa,
  lab44So3LieAlgebra,
  lab45EkfFactorGraphSlam,
  lab46TsdfNerf4dgs,
  lab47GenieTokenizersVicreg,
  lab48SensorPhysicsSim2Real
];
