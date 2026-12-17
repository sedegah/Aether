import { useState } from "react";
import { Cpu } from "lucide-react";
import { api } from "../api";
import type { AcceleratorTraceResponse, Dataflow } from "../types";

export function AcceleratorLab() {
  const [arraySize, setArraySize] = useState(4);
  const [dim, setDim] = useState(6);
  const [dataflow, setDataflow] = useState<Dataflow>("output_stationary");
  const [dmaBw, setDmaBw] = useState(8);
  const [doubleBuf, setDoubleBuf] = useState(false);
  const [trace, setTrace] = useState<AcceleratorTraceResponse | null>(null);
  const [stepIdx, setStepIdx] = useState(0);

  const run = async () => {
    const res = await api.traceAccelerator({
      accelerator: {
        enabled: true,
        array_size: arraySize,
        dataflow,
        dma_bytes_per_cycle: dmaBw,
        double_buffer: doubleBuf,
      },
      m: dim,
      k: dim,
      n: dim,
    });
    setTrace(res);
    setStepIdx(0);
  };

  const grid = trace?.snapshots[stepIdx] ?? [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2">
            Array:
            <select value={arraySize} onChange={(e) => setArraySize(Number(e.target.value))} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5">
              {[2, 4, 8].map((n) => <option key={n} value={n}>{n} × {n} PEs</option>)}
            </select>
          </label>
          <label className="flex items-center gap-2">
            Matrix:
            <select value={dim} onChange={(e) => setDim(Number(e.target.value))} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5">
              {[4, 6, 8, 12].map((n) => <option key={n} value={n}>{n} × {n}</option>)}
            </select>
          </label>
          <select value={dataflow} onChange={(e) => setDataflow(e.target.value as Dataflow)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5">
            <option value="output_stationary">Output-Stationary (OS)</option>
            <option value="weight_stationary">Weight-Stationary (WS)</option>
          </select>
          <label className="flex items-center gap-2">
            DMA B/cyc:
            <input type="number" min={1} max={64} value={dmaBw} onChange={(e) => setDmaBw(Number(e.target.value))} className="w-16 rounded border border-slate-700 bg-slate-950 px-2 py-1" />
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={doubleBuf} onChange={(e) => setDoubleBuf(e.target.checked)} />
            Double-Buffer
          </label>
        </div>
        <button onClick={run} className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 font-semibold text-white hover:bg-emerald-500">
          <Cpu className="h-4 w-4" /> Simulate Systolic Array
        </button>
      </div>

      {trace && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-7">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                PE Wavefront Activity — Compute Cycle {stepIdx + 1} / {trace.snapshots.length}
              </h3>
              <input
                type="range"
                min={0}
                max={Math.max(0, trace.snapshots.length - 1)}
                value={stepIdx}
                onChange={(e) => setStepIdx(Number(e.target.value))}
                className="w-48 accent-emerald-500"
              />
            </div>
            <div
              className="mx-auto grid max-w-md gap-2"
              style={{ gridTemplateColumns: `repeat(${arraySize}, minmax(0, 1fr))` }}
            >
              {grid.flatMap((row, r) =>
                row.map((active, c) => (
                  <div
                    key={`${r}-${c}`}
                    className={`flex aspect-square flex-col items-center justify-center rounded-lg border font-mono text-xs transition-colors ${
                      active
                        ? "border-emerald-400 bg-emerald-500/30 text-emerald-200 shadow-lg shadow-emerald-950/50"
                        : "border-slate-800 bg-slate-950 text-slate-600"
                    }`}
                  >
                    <span className="font-bold">PE({r},{c})</span>
                    <span className="text-[10px]">{active ? "MAC" : "IDLE"}</span>
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Accelerator Telemetry
            </h3>
            <dl className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div className="rounded-lg bg-slate-950 p-3"><dt className="text-slate-400">Total Cycles</dt><dd className="text-lg font-bold text-amber-300">{trace.metrics.total_cycles}</dd></div>
              <div className="rounded-lg bg-slate-950 p-3"><dt className="text-slate-400">PE Utilization</dt><dd className="text-lg font-bold text-emerald-300">{(trace.metrics.pe_utilization * 100).toFixed(1)}%</dd></div>
              <div className="rounded-lg bg-slate-950 p-3"><dt className="text-slate-400">Compute Cycles</dt><dd className="text-base font-semibold">{trace.metrics.compute_cycles}</dd></div>
              <div className="rounded-lg bg-slate-950 p-3"><dt className="text-slate-400">DMA Load / Store</dt><dd className="text-base font-semibold">{trace.metrics.dma_load_cycles} / {trace.metrics.dma_store_cycles}</dd></div>
              <div className="rounded-lg bg-slate-950 p-3"><dt className="text-slate-400">Throughput</dt><dd className="text-base font-semibold text-cyan-300">{trace.metrics.throughput_ops_per_cycle.toFixed(2)} ops/cyc</dd></div>
              <div className="rounded-lg bg-slate-950 p-3"><dt className="text-slate-400">Op Intensity</dt><dd className="text-base font-semibold text-indigo-300">{trace.metrics.operational_intensity.toFixed(2)} ops/B</dd></div>
            </dl>
          </div>
        </div>
      )}
    </div>
  );
}
