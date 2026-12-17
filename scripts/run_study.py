"""Headless CLI script to run AETHER's core research investigations and print summary tables."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.experiments import run_dse, run_experiment
from shared.schemas import (
    AcceleratorConfig,
    CpuConfig,
    CpuModel,
    DseRequest,
    ExperimentConfig,
    Precision,
    ReplacementPolicy,
    WorkloadConfig,
    WorkloadKind,
)


def main() -> None:
    print("=== AETHER Research Study 1: Processor Microarchitecture Comparison (8x8 INT8 GEMM) ===")
    for label, model, fwd, bpred in [
        ("Single-Cycle", CpuModel.SINGLE_CYCLE, True, "static_not_taken"),
        ("Multi-Cycle", CpuModel.MULTI_CYCLE, True, "static_not_taken"),
        ("5-Stage (No Fwd)", CpuModel.PIPELINE, False, "static_not_taken"),
        ("5-Stage (Fwd + 2-bit BHT)", CpuModel.PIPELINE, True, "two_bit_bht"),
    ]:
        cfg = ExperimentConfig(
            name=label,
            cpu=CpuConfig(model=model, forwarding=fwd, branch_predictor=bpred),  # type: ignore[arg-type]
            workload=WorkloadConfig(kind=WorkloadKind.MATMUL, matrix_size=8, precision=Precision.INT8),
        )
        res = run_experiment(cfg)
        print(
            f"  {label:<28} cycles={res.simulated.sim_cycles:>7,}  "
            f"CPI={res.simulated.cpi:>5.2f}  energy={res.energy.total_pj / 1e3:>8.1f} nJ"
        )

    print("\n=== AETHER Research Study 2: Systolic Array Scaling (8x8 INT8 GEMM) ===")
    for arr_n in (2, 4, 8):
        cfg = ExperimentConfig(
            name=f"Systolic {arr_n}x{arr_n}",
            accelerator=AcceleratorConfig(enabled=True, array_size=arr_n),
            workload=WorkloadConfig(kind=WorkloadKind.MATMUL, matrix_size=8, precision=Precision.INT8),
        )
        res = run_experiment(cfg)
        assert res.accelerator is not None
        print(
            f"  {arr_n}x{arr_n} Systolic                 cycles={res.simulated.sim_cycles:>7,}  "
            f"PE_util={res.accelerator.pe_utilization * 100:>5.1f}%  "
            f"energy={res.energy.total_pj / 1e3:>8.1f} nJ"
        )

    print("\n=== AETHER Research Study 3: Cache Design-Space Exploration (Pareto Frontier) ===")
    dse = run_dse(
        DseRequest(
            name="study3-cache",
            base_config=ExperimentConfig(
                workload=WorkloadConfig(kind=WorkloadKind.MATMUL, matrix_size=8, precision=Precision.INT8)
            ),
            l1d_sizes=[256, 1024, 4096],
            associativities=[1, 2, 4],
            replacements=[ReplacementPolicy.LRU, ReplacementPolicy.FIFO],
            precisions=[Precision.INT8],
        )
    )
    print(f"  Explored {dse.total_runs} configs -> {len(dse.pareto_ids)} Pareto-optimal designs:")
    pareto_set = set(dse.pareto_ids)
    for r in dse.results:
        if r.id in pareto_set:
            print(
                f"    * {r.config.name:<38} cycles={r.simulated.sim_cycles:>7,}  "
                f"energy={r.energy.total_pj / 1e3:>8.1f} nJ"
            )


if __name__ == "__main__":
    main()
