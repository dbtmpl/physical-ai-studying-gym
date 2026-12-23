import type { LabDefinition } from "../../types/lab";
import { labL1TransformerRopeGqa } from "./labL1TransformerRopeGqa.js";
import { labL2ChinchillaScalingMup } from "./labL2ChinchillaScalingMup.js";

export const PILLAR6_LLM_LABS: LabDefinition[] = [
  labL1TransformerRopeGqa,
  labL2ChinchillaScalingMup
];
