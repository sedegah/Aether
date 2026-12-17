export type CpuModel = "single_cycle" | "multi_cycle" | "pipeline";
export type Precision = "fp32" | "fp16" | "int8";
export type Dataflow = "output_stationary" | "weight_stationary";
export type ReplacementPolicy = "lru" | "fifo" | "random";

export interface CacheStats {
  name: string;
  accesses: number;
  hits: number;
  misses: number;
  hit_rate: number;
  miss_rate: number;
  writebacks: number;
  bytes_transferred: number;
  compulsory_misses: number;
  capacity_misses: number;
  conflict_misses: number;
}

export interface SimulatedMetrics {
  sim_cycles: number;
  sim_time_ns: number;
  retired_instructions: number;
  cpi: number;
  ipc: number;
  data_hazard_stalls: number;
  load_use_stalls: number;
  control_flushes: number;
  memory_stalls: number;
  branch_count: number;
  branch_mispredictions: number;
  amat_cycles: number;
  dram_bytes_moved: number;
  caches: CacheStats[];
}

export interface AcceleratorMetrics {
  total_cycles: number;
  dma_load_cycles: number;
  compute_cycles: number;
  dma_store_cycles: number;
  total_macs: number;
  pe_utilization: number;
  throughput_ops_per_cycle: number;
  operational_intensity: number;
}

export interface EnergyEstimate {
  measurement_class: "analytical_estimate";
  profile_name: string;
  compute_pj: number;
  memory_pj: number;
  communication_pj: number;
  static_pj: number;
  total_pj: number;
  edp_pj_ns: number;
}

export interface ReproducibilityMeta {
  engine_version: string;
  git_commit: string;
  seed: number;
  fidelity_level: string;
  assumptions: string[];
  validation_references: string[];
}

export interface ExperimentResult {
  id: string;
  created_at: string;
  manifest_hash: string;
  config: {
    name: string;
    cpu: { model: CpuModel; forwarding: boolean; branch_predictor: string; clock_mhz: number };
    memory: { l1d: { capacity_bytes: number; associativity: number; replacement: ReplacementPolicy } };
    workload: { kind: string; matrix_size: number; precision: Precision; tiling: boolean };
  };
  reproducibility: ReproducibilityMeta;
  simulated: SimulatedMetrics;
  accelerator: AcceleratorMetrics | null;
  energy: EnergyEstimate;
  accuracy: {
    precision: Precision;
    mse: number;
    sqnr_db: number;
    reference_accuracy: number | null;
    simulated_accuracy: number | null;
    exact_match: boolean;
  } | null;
  host: { host_wall_time_ms: number; sim_kips: number };
}

export interface CycleTraceEvent {
  cycle: number;
  stages: Record<string, number | null>;
  disasm: Record<string, string | null>;
  stalled: boolean;
  flushed: boolean;
  forwarding: string[];
  reg_write: [number, number] | null;
}

export interface SessionState {
  session_id: string;
  pc: number;
  halted: boolean;
  sim_cycles: number;
  retired_instructions: number;
  registers: number[];
  last_event: CycleTraceEvent | null;
  recent_events: CycleTraceEvent[];
  caches: CacheStats[];
  data_hazard_stalls: number;
  load_use_stalls: number;
  control_flushes: number;
  memory_stalls: number;
}

export interface DseResponse {
  total_runs: number;
  results: ExperimentResult[];
  pareto_ids: string[];
}

export interface AcceleratorTraceResponse {
  metrics: AcceleratorMetrics;
  snapshots: number[][][];
}
