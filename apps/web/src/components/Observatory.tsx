import { useState } from "react";
import { Play, RotateCcw, StepForward } from "lucide-react";
import { api } from "../api";
import type { CpuModel, SessionState } from "../types";

const DEFAULT_ASM = `.data
arr: .word 10, 20, 30, 40
out: .word 0
.text
_start:
    la s0, arr
    li t0, 4
    li t1, 0
    li t2, 0
loop:
    bge t1, t0, done
    lw t3, 0(s0)
    add t2, t2, t3
    addi s0, s0, 4
    addi t1, t1, 1
    j loop
done:
    la s1, out
    sw t2, 0(s1)
    mv a0, t2
    ecall`;

const ABI = [
  "zero","ra","sp","gp","tp","t0","t1","t2","s0","s1","a0","a1","a2","a3","a4","a5",
  "a6","a7","s2","s3","s4","s5","s6","s7","s8","s9","s10","s11","t3","t4","t5","t6",
];

export function Observatory() {
  const [assembly, setAssembly] = useState(DEFAULT_ASM);
  const [model, setModel] = useState<CpuModel>("pipeline");
  const [forwarding, setForwarding] = useState(true);
  const [bht, setBht] = useState(true);
  const [state, setState] = useState<SessionState | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    try {
      setError(null);
      const s = await api.createSession({
        assembly,
        cpu: {
          model,
          forwarding,
          branch_predictor: bht ? "two_bit_bht" : "static_not_taken",
        },
      });
      setState(s);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const step = async (cycles: number) => {
    if (!state) return;
    try {
      setError(null);
      const next = await api.stepSession(state.session_id, cycles);
      setState(next);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-5">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold tracking-wide text-cyan-300 uppercase">
            RV32I/M Assembly Program
          </h2>
          <button
            onClick={load}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-cyan-500"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Load Core
          </button>
        </div>

        <div className="grid grid-cols-3 gap-2 text-xs">
          <select
            value={model}
            onChange={(e) => setModel(e.target.value as CpuModel)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5"
          >
            <option value="single_cycle">Single-Cycle</option>
            <option value="multi_cycle">Multi-Cycle</option>
            <option value="pipeline">5-Stage Pipeline</option>
          </select>
          <label className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5">
            <input type="checkbox" checked={forwarding} onChange={(e) => setForwarding(e.target.checked)} />
            Forwarding
          </label>
          <label className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5">
            <input type="checkbox" checked={bht} onChange={(e) => setBht(e.target.checked)} />
            2-Bit BHT
          </label>
        </div>

        <textarea
          value={assembly}
          onChange={(e) => setAssembly(e.target.value)}
          rows={18}
          spellCheck={false}
          className="w-full rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-emerald-300 focus:border-cyan-500 focus:outline-none"
        />
        {error && <p className="rounded bg-rose-950/60 p-2 text-xs text-rose-300">{error}</p>}
      </div>

      <div className="space-y-4 lg:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex gap-2">
            <button
              disabled={!state || state.halted}
              onClick={() => step(1)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40 hover:bg-indigo-500"
            >
              <StepForward className="h-3.5 w-3.5" /> Step +1 Cycle
            </button>
            <button
              disabled={!state || state.halted}
              onClick={() => step(5)}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium disabled:opacity-40 hover:bg-slate-700"
            >
              +5 Cycles
            </button>
            <button
              disabled={!state || state.halted}
              onClick={() => step(250)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40 hover:bg-emerald-500"
            >
              <Play className="h-3.5 w-3.5" /> Run to Halt
            </button>
          </div>
          {state && (
            <div className="flex flex-wrap gap-3 font-mono text-xs text-slate-300">
              <span>PC: <b className="text-cyan-300">0x{state.pc.toString(16).padStart(4, "0")}</b></span>
              <span>Cycles: <b className="text-amber-300">{state.sim_cycles}</b></span>
              <span>Retired: <b className="text-emerald-300">{state.retired_instructions}</b></span>
              <span>Stalls: <b className="text-rose-300">{state.load_use_stalls + state.data_hazard_stalls + state.memory_stalls}</b></span>
              <span>Flushes: <b className="text-orange-300">{state.control_flushes}</b></span>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Pipeline Stage Timeline (Last 12 Cycles)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-3">Cycle</th>
                  <th className="py-1.5 pr-3">IF</th>
                  <th className="py-1.5 pr-3">ID</th>
                  <th className="py-1.5 pr-3">EX</th>
                  <th className="py-1.5 pr-3">MEM</th>
                  <th className="py-1.5 pr-3">WB</th>
                  <th className="py-1.5">Events</th>
                </tr>
              </thead>
              <tbody>
                {(state?.recent_events.slice(-12) ?? []).map((ev) => (
                  <tr key={ev.cycle} className="border-b border-slate-800/60">
                    <td className="py-1 pr-3 text-slate-400">{ev.cycle}</td>
                    {(["IF", "ID", "EX", "MEM", "WB"] as const).map((st) => (
                      <td key={st} className="py-1 pr-3 text-cyan-200">
                        {ev.disasm[st] ?? (ev.stages[st] != null ? `0x${ev.stages[st]!.toString(16)}` : "—")}
                      </td>
                    ))}
                    <td className="py-1">
                      {ev.stalled && <span className="mr-1 rounded bg-rose-900/70 px-1.5 py-0.5 text-[10px] text-rose-200">STALL</span>}
                      {ev.flushed && <span className="mr-1 rounded bg-amber-900/70 px-1.5 py-0.5 text-[10px] text-amber-200">FLUSH</span>}
                      {ev.forwarding.map((f, i) => (
                        <span key={i} className="mr-1 rounded bg-emerald-900/70 px-1.5 py-0.5 text-[10px] text-emerald-200">{f}</span>
                      ))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Register File (x0 – x31)
          </h3>
          <div className="grid grid-cols-4 gap-1.5 font-mono text-xs sm:grid-cols-8">
            {(state?.registers ?? Array(32).fill(0)).map((val, idx) => (
              <div
                key={idx}
                className={`rounded border px-2 py-1 ${
                  val !== 0 ? "border-cyan-700/60 bg-cyan-950/40 text-cyan-200" : "border-slate-800 bg-slate-950/60 text-slate-500"
                }`}
              >
                <div className="text-[10px] text-slate-400">x{idx} ({ABI[idx]})</div>
                <div className="truncate font-semibold">{val}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
