import { useState } from "react";
import { Activity, Cpu, Database, GitCompare, Sparkles } from "lucide-react";
import { AcceleratorLab } from "./components/AcceleratorLab";
import { CompareLab } from "./components/CompareLab";
import { HistoryView } from "./components/HistoryView";
import { Observatory } from "./components/Observatory";
import { OptimizerLab } from "./components/OptimizerLab";

type Tab = "observatory" | "compare" | "accelerator" | "optimizer" | "history";

const TABS: { id: Tab; label: string; icon: typeof Activity }[] = [
  { id: "observatory", label: "Processor Observatory", icon: Activity },
  { id: "compare", label: "Comparison Lab", icon: GitCompare },
  { id: "accelerator", label: "Accelerator Lab", icon: Cpu },
  { id: "optimizer", label: "Pareto Optimizer", icon: Sparkles },
  { id: "history", label: "Archive & Reports", icon: Database },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("observatory");

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">
              AETHER <span className="font-normal text-cyan-400">· Research Studio</span>
            </h1>
            <p className="text-xs text-slate-400">
              RISC-V RV32I/M · Memory Hierarchy · Systolic Array · Reproducible Computer Architecture Lab
            </p>
          </div>
          <nav className="flex flex-wrap gap-1.5">
            {TABS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => setTab(id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  tab === id
                    ? "bg-cyan-600 text-white"
                    : "bg-slate-900 text-slate-300 hover:bg-slate-800"
                }`}
              >
                <Icon className="h-3.5 w-3.5" /> {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-6 py-6">
        {tab === "observatory" && <Observatory />}
        {tab === "compare" && <CompareLab />}
        {tab === "accelerator" && <AcceleratorLab />}
        {tab === "optimizer" && <OptimizerLab />}
        {tab === "history" && <HistoryView />}
      </main>
    </div>
  );
}
