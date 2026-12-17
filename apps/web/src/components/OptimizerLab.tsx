import { useState } from "react";
import { Sparkles } from "lucide-react";
import { api } from "../api";
import type { DseResponse, Precision, ReplacementPolicy } from "../types";
import { PlotChart } from "./PlotChart";

export function OptimizerLab() {
  const [size, setSize] = useState(8);
  const [dse, setDse] = useState<DseResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const runDse = async () => {
    setLoading(true);
    try {
      const res = await api.runDse({
        name: `dse-gemm${size}`,
        l1d_sizes: [256, 1024, 4096],
        associativities: [1, 2, 4],
        replacements: ["lru", "fifo"] as ReplacementPolicy[],
        precisions: ["int8"] as Precision[],
        base_config: { workload: { kind: "matmul", matrix_size: size, precision: "int8" } },
      });
      setDse(res);
    } finally {
      setLoading(false);
    }
  };

  const paretoSet = new Set(dse?.pareto_ids ?? []);
  const optimal = dse?.results.filter((r) => paretoSet.has(r.id)) ?? [];
  const dominated = dse?.results.filter((r) => !paretoSet.has(r.id)) ?? [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
        <div className="flex items-center gap-3">
          <span className="text-slate-300">Sweep: L1D (256B, 1KB, 4KB) × Assoc (1, 2, 4) × Policy (LRU, FIFO) = 18 configs</span>
          <select value={size} onChange={(e) => setSize(Number(e.target.value))} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5">
            {[6, 8, 10].map((n) => <option key={n} value={n}>GEMM {n}×{n}</option>)}
          </select>
        </div>
        <button
          onClick={runDse}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-4 py-2 font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
        >
          <Sparkles className="h-4 w-4" /> {loading ? "Exploring 18 Designs..." : "Run Pareto Optimizer"}
        </button>
      </div>

      {dse && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-7">
            <PlotChart
              className="h-80 w-full"
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  name: "Dominated Designs",
                  x: dominated.map((r) => r.simulated.sim_cycles),
                  y: dominated.map((r) => r.energy.total_pj / 1000),
                  text: dominated.map((r) => r.config.name),
                  marker: { color: "#64748b", size: 9 },
                },
                {
                  type: "scatter",
                  mode: "markers+lines",
                  name: "Pareto Frontier (Optimal)",
                  x: optimal.map((r) => r.simulated.sim_cycles),
                  y: optimal.map((r) => r.energy.total_pj / 1000),
                  text: optimal.map((r) => r.config.name),
                  marker: { color: "#10b981", size: 12, symbol: "diamond" },
                  line: { color: "#10b981", dash: "dot" },
                },
              ]}
              layout={{
                title: "Design-Space Pareto Frontier (Cycles vs. Analytical Energy)",
                xaxis: { title: "Simulated Cycles (lower is faster)", gridcolor: "#1e293b" },
                yaxis: { title: "Analytical Energy Estimate (nJ, lower is greener)", gridcolor: "#1e293b" },
              }}
            />
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-5">
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
              Pareto-Optimal Configurations ({optimal.length} / {dse.total_runs})
            </h3>
            <div className="space-y-2 text-xs">
              {optimal.map((r) => (
                <div key={r.id} className="rounded-lg border border-emerald-800/60 bg-emerald-950/20 p-3 font-mono">
                  <div className="font-semibold text-emerald-200">{r.config.name}</div>
                  <div className="mt-1 text-slate-300">
                    Cycles: <b>{r.simulated.sim_cycles.toLocaleString()}</b> · Energy: <b>{(r.energy.total_pj / 1000).toFixed(1)} nJ</b> · AMAT: <b>{r.simulated.amat_cycles.toFixed(2)}</b>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
