# ADR-002: Strict Metric Epistemology (Simulated vs. Analytical vs. Host)

**Status:** Accepted  
**Date:** 2026-12-16

## Context
Architecture simulators can mislead readers if host laptop wall-clock execution time is conflated with simulated processor time, or if analytical energy estimates are presented as physical power measurements.

## Decision
Enforce strict schema separation in `shared/schemas/`:
- `SimulatedMetrics`: `sim_cycles`, `retired_instructions`, `cpi`, `ipc`, stall counts, cache hits/misses, AMAT.
- `EnergyEstimate`: `total_pj`, component breakdown (`compute_pj`, `memory_pj`, `communication_pj`, `static_pj`), and a mandatory literal tag `measurement_class = "analytical_estimate"` citing the active technology profile (e.g. `horowitz_45nm`).
- `HostMetrics`: `host_wall_time_ms` and `sim_kips` (simulator throughput), never plotted alongside `sim_time_ns`.

## Consequences
Every API payload, database row, and Research Studio chart enforces this boundary by construction.
