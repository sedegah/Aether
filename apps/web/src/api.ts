import type {
  AcceleratorTraceResponse,
  CpuModel,
  Dataflow,
  DseResponse,
  ExperimentResult,
  Precision,
  ReplacementPolicy,
  SessionState,
} from "./types";

const BASE = "/api/v1";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => req<{ status: string; version: string }>("/health"),
  listExperiments: () => req<ExperimentResult[]>("/experiments?limit=50"),
  compareProcessors: (workload: { kind: string; matrix_size: number; precision: Precision; tiling: boolean }) =>
    req<ExperimentResult[]>("/compare/processors", {
      method: "POST",
      body: JSON.stringify({ workload }),
    }),
  createSession: (payload: {
    assembly: string;
    cpu: { model: CpuModel; forwarding: boolean; branch_predictor: string };
  }) =>
    req<SessionState>("/sessions", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  stepSession: (sid: string, cycles: number) =>
    req<SessionState>(`/sessions/${sid}/step`, {
      method: "POST",
      body: JSON.stringify({ cycles }),
    }),
  traceAccelerator: (payload: {
    accelerator: { enabled: boolean; array_size: number; dataflow: Dataflow; dma_bytes_per_cycle: number; double_buffer: boolean };
    m: number;
    k: number;
    n: number;
  }) =>
    req<AcceleratorTraceResponse>("/accelerator/trace", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runDse: (payload: {
    name: string;
    l1d_sizes: number[];
    associativities: number[];
    replacements: ReplacementPolicy[];
    precisions: Precision[];
    base_config: { workload: { kind: string; matrix_size: number; precision: Precision } };
  }) =>
    req<DseResponse>("/dse", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportUrl: (id: string, fmt: "json" | "csv" | "markdown") => `${BASE}/experiments/${id}/export?fmt=${fmt}`,
};
