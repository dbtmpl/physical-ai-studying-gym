import type { LabDefinition } from "../../types/lab";
import { lab01Conservation } from "./lab01Conservation";
import { lab02FlowMatching } from "./lab02FlowMatching";
import { lab03AdjointsConformal } from "./lab03AdjointsConformal";
import { lab04PdeArchetypes } from "./lab04PdeArchetypes";
import { lab05SymplecticEquivariance } from "./lab05SymplecticEquivariance";
import { lab06SpectralBiasFourier } from "./lab06SpectralBiasFourier";
import { lab07PidLqrMppi } from "./lab07PidLqrMppi";
import { lab08BcDaggerRecap } from "./lab08BcDaggerRecap";
import { lab09GpuRooflineAoti } from "./lab09GpuRooflineAoti";
import { lab010PinnsDiffPhysSol } from "./lab010PinnsDiffPhysSol";
import { lab011ScaleInvariantHig } from "./lab011ScaleInvariantHig";
import { lab012DiffPhysControlRl } from "./lab012DiffPhysControlRl";

export {
  lab01Conservation,
  lab02FlowMatching,
  lab03AdjointsConformal,
  lab04PdeArchetypes,
  lab05SymplecticEquivariance,
  lab06SpectralBiasFourier,
  lab07PidLqrMppi,
  lab08BcDaggerRecap,
  lab09GpuRooflineAoti,
  lab010PinnsDiffPhysSol,
  lab011ScaleInvariantHig,
  lab012DiffPhysControlRl
};

export const FOUNDATIONS_LABS: LabDefinition[] = [
  lab01Conservation,
  lab02FlowMatching,
  lab03AdjointsConformal,
  lab04PdeArchetypes,
  lab05SymplecticEquivariance,
  lab06SpectralBiasFourier,
  lab07PidLqrMppi,
  lab08BcDaggerRecap,
  lab09GpuRooflineAoti,
  lab010PinnsDiffPhysSol,
  lab011ScaleInvariantHig,
  lab012DiffPhysControlRl
];
