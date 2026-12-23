import type { LabDefinition } from "../../types/lab";
import { labG1GroupSteerable } from "./labG1GroupSteerable.js";
import { labG2GnnOversmoothingWl } from "./labG2GnnOversmoothingWl.js";
import { labG3HyperbolicPoincare } from "./labG3HyperbolicPoincare.js";

export const GEOM_DYNAMICAL_LABS: LabDefinition[] = [
  labG1GroupSteerable,
  labG2GnnOversmoothingWl,
  labG3HyperbolicPoincare
];
