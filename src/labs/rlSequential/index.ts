import type { LabDefinition } from "../../types/lab";
import { labR1HmmKalmanRts } from "./labR1HmmKalmanRts.js";
import { labR2MdpBellmanTdGae } from "./labR2MdpBellmanTdGae.js";
import { labR3MetaProtoNetMaml } from "./labR3MetaProtoNetMaml.js";

export const RL_SEQUENTIAL_LABS: LabDefinition[] = [
  labR1HmmKalmanRts,
  labR2MdpBellmanTdGae,
  labR3MetaProtoNetMaml
];
