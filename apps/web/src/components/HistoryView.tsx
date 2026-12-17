import { useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import { api } from "../api";
import type { ExperimentResult } from "../types";

export function HistoryView() {
  const [items, setItems] = useState<ExperimentResult[]>([]);

  const load = async () => {
    setItems(await api.listExperiments());
  };

  useEffect(() => {
    void load();
  }, []);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-cyan-300">Reproducible Experiment Archive</h2>
        <button onClick={load} className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs hover:bg-slate-700">
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </button>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left font-mono text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400">
              <th className="py-2 pr-3">ID / Hash</th>
              <th className="py-2 pr-3">Name</th>
              <th className="py-2 pr-3">Fidelity</th>
              <th className="py-2 pr-3">Sim Cycles</th>
              <th className="py-2 pr-3">CPI</th>
              <th className="py-2 pr-3">Est. Energy</th>
              <th className="py-2">Publication Export</th>
            </tr>
          </thead>
          <tbody>
            {items.map((r) => (
              <tr key={r.id} className="border-b border-slate-800/60">
                <td className="py-2 pr-3 text-slate-400">{r.id} · {r.manifest_hash.slice(0, 8)}</td>
                <td className="py-2 pr-3 font-medium text-slate-200">{r.config.name}</td>
                <td className="py-2 pr-3 text-indigo-300">{r.reproducibility.fidelity_level}</td>
                <td className="py-2 pr-3 text-amber-300">{r.simulated.sim_cycles.toLocaleString()}</td>
                <td className="py-2 pr-3">{r.simulated.cpi.toFixed(2)}</td>
                <td className="py-2 pr-3">{(r.energy.total_pj / 1000).toFixed(1)} nJ</td>
                <td className="py-2">
                  <div className="flex gap-2">
                    {(["json", "csv", "markdown"] as const).map((fmt) => (
                      <a
                        key={fmt}
                        href={api.exportUrl(r.id, fmt)}
                        className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-0.5 text-[10px] uppercase text-cyan-300 hover:bg-slate-700"
                      >
                        <Download className="h-3 w-3" /> {fmt}
                      </a>
                    ))}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
