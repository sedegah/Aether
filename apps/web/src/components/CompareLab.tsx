import { useState } from "react";
import { GitCompare } from "lucide-react";
import { api } from "../api";
import type { ExperimentResult, Precision } from "../types";
import { PlotChart } from "./PlotChart";

export function CompareLab() {
  const [kind, setKind] = useState("matmul");
  const [size, setSize] = useState(8);
  const [precision, setPrecision] = useState<Precision>("int8");
  const [tiling, setTiling] = useState(false);
  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [loading, setLoading] = useState(false);

  const runCompare = async () => {
    setLoading(true);
    try {
      const data = await api.compareProcessors({ kind, matrix_size: size, precision, tiling });
      setResults(data);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <select value={kind} onChange={(e) => setKind(e.target.value)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5">
            <option value="matmul">Matrix Multiplication (GEMM)</option>
            <option value="mlp">Neural Network Inference (MLP)</option>
          </select>
          <select value={size} onChange={(e) => setSize(Number(e.target.value))} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5">
            {[4, 6, 8, 12, 16].map((n) => (
              <option key={n} value={n}>{n} × {n}</option>
            ))}
          </select>
          <select value={precision} onChange={(e) => setPrecision(e.target.value as Precision)} className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5">
            <option value="int8">INT8</option>
            <option value="fp16">FP16</option>
            <option value="fp32">FP32 Ref</option>
          </select>
          <label className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5">
            <input type="checkbox" checked={tiling} onChange={(e) => setTiling(e.target.checked)} />
            Cache Tiling
          </label>
        </div>
        <button
          onClick={runCompare}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
        >
          <GitCompare className="h-4 w-4" /> {loading ? "Simulating 3 Cores..." : "Compare 3 Processors"}
        </button>
      </div>

      {results.length > 0 && (
        <>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {results.map((r) => (
              <div key={r.id} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-cyan-300">{r.config.name}</h3>
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                    {r.reproducibility.fidelity_level}
                  </span>
                </div>
                <dl className="mt-3 grid grid-cols-2 gap-2 font-mono text-xs">
                  <div><dt className="text-slate-400">Sim Cycles</dt><dd className="text-base font-bold text-amber-300">{r.simulated.sim_cycles.toLocaleString()}</dd></div>
                  <div><dt className="text-slate-400">CPI / IPC</dt><dd className="text-base font-bold text-emerald-300">{r.simulated.cpi.toFixed(2)} / {r.simulated.ipc.toFixed(2)}</dd></div>
                  <div><dt className="text-slate-400">Data/LU Stalls</dt><dd>{r.simulated.data_hazard_stalls} / {r.simulated.load_use_stalls}</dd></div>
                  <div><dt className="text-slate-400">Branch Flushes</dt><dd>{r.simulated.control_flushes}</dd></div>
                  <div><dt className="text-slate-400">AMAT</dt><dd>{r.simulated.amat_cycles.toFixed(2)} cyc</dd></div>
                  <div><dt className="text-slate-400">Est. Energy</dt><dd>{(r.energy.total_pj / 1000).toFixed(1)} nJ</dd></div>
                </dl>
                <div className="mt-2 border-t border-slate-800 pt-2 text-[10px] text-slate-500">
                  Host wall time: {r.host.host_wall_time_ms.toFixed(1)} ms · Exact output: {r.accuracy?.exact_match ? "PASS" : "DIFF"}
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <PlotChart
                data={[
                  {
                    type: "bar",
                    name: "Simulated Cycles",
                    x: results.map((r) => r.config.name),
                    y: results.map((r) => r.simulated.sim_cycles),
                    marker: { color: ["#38bdf8", "#f59e0b", "#10b981"] },
                  },
                ]}
                layout={{ title: "Total Simulated Cycles (Lower is Better)" }}
              />
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <PlotChart
                data={[
                  { type: "bar", name: "Data Hazard Stalls", x: results.map((r) => r.config.name), y: results.map((r) => r.simulated.data_hazard_stalls) },
                  { type: "bar", name: "Load-Use Stalls", x: results.map((r) => r.config.name), y: results.map((r) => r.simulated.load_use_stalls) },
                  { type: "bar", name: "Control Flushes", x: results.map((r) => r.config.name), y: results.map((r) => r.simulated.control_flushes) },
                  { type: "bar", name: "Memory Stalls", x: results.map((r) => r.config.name), y: results.map((r) => r.simulated.memory_stalls) },
                ]}
                layout={{ barmode: "stack", title: "Pipeline Penalty Breakdown (Cycles)" }}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
