"""Design-Space Exploration (DSE) generator and Pareto-frontier optimizer."""

from __future__ import annotations

import itertools
from collections.abc import Iterator

from shared.schemas import DseRequest, DseResponse, ExperimentConfig, ExperimentResult

from .runner import run_experiment


def generate_dse_configs(req: DseRequest) -> list[ExperimentConfig]:
    """Generate Cartesian product of architecture configurations for DSE."""
    configs: list[ExperimentConfig] = []
    combos = itertools.product(req.l1d_sizes, req.associativities, req.replacements, req.precisions)
    for idx, (cap, assoc, repl, prec) in enumerate(combos):
        cfg = req.base_config.model_copy(deep=True)
        cfg.name = f"{req.name}-{idx:03d}-l1d{cap // 1024}k-w{assoc}-{repl.value}-{prec.value}"
        cfg.memory.l1d.capacity_bytes = cap
        cfg.memory.l1d.associativity = assoc
        cfg.memory.l1d.replacement = repl
        cfg.workload.precision = prec
        configs.append(cfg)
    return configs


def compute_pareto_ids(results: list[ExperimentResult]) -> list[str]:
    """Find non-dominated experiment IDs minimizing (sim_cycles, energy.total_pj)."""
    pareto: list[str] = []
    for cand in results:
        c_cyc = cand.simulated.sim_cycles
        c_eng = cand.energy.total_pj
        dominated = False
        for other in results:
            if other.id == cand.id:
                continue
            o_cyc = other.simulated.sim_cycles
            o_eng = other.energy.total_pj
            if o_cyc <= c_cyc and o_eng <= c_eng and (o_cyc < c_cyc or o_eng < c_eng):
                dominated = True
                break
        if not dominated:
            pareto.append(cand.id)
    return pareto


def run_dse(req: DseRequest) -> DseResponse:
    configs = generate_dse_configs(req)
    results = [run_experiment(cfg) for cfg in configs]
    return DseResponse(
        total_runs=len(results),
        results=results,
        pareto_ids=compute_pareto_ids(results),
    )


def stream_dse(req: DseRequest) -> Iterator[tuple[int, int, ExperimentResult]]:
    configs = generate_dse_configs(req)
    total = len(configs)
    for idx, cfg in enumerate(configs, start=1):
        yield idx, total, run_experiment(cfg)
