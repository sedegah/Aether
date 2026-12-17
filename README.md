# AETHER — Computer Architecture Research Platform

> **Understanding. Simulating. Optimising. Engineering.**  
> An integrated, interactive, and reproducible open-source platform for exploring the relationship between RISC-V processor architecture, memory hierarchies, and systolic-array AI accelerators — designed with a direct pathway from software simulation to FPGA hardware.

---

## Signature Workspaces

- **Live Processor Observatory:** Step cycle-by-cycle through RV32I/M assembly across Single-Cycle, Multi-Cycle, and 5-Stage Pipelined cores with live hazard stalls, forwarding bypasses, branch flushes, and `x0`–`x31` register inspection.
- **Architecture Comparison Lab:** Compare Single-Cycle, 5-Stage (No Forwarding), and 5-Stage (Forwarding + 2-Bit BHT) side-by-side on real Workload IR benchmarks.
- **Accelerator Design Lab:** Configure $2\times2$, $4\times4$, and $8\times8$ systolic arrays (Output-Stationary / Weight-Stationary), DMA bandwidth, and double-buffering, and scrub cycle-by-cycle PE wavefront activity.
- **Architecture Optimizer (DSE):** Automate Cartesian design-space exploration across cache sizes, associativities, and replacement policies and visualize the **Pareto frontier** (Simulated Cycles vs. Analytical Energy).
- **Reproducible Archive & Publication Reports:** Every run preserves `manifest_hash`, `fidelity_level` (`L1`–`L4`), `git_commit`, assumptions, and exports JSON, CSV, and Markdown research reports.

---

## Architecture & Documentation

| Document | Path | Purpose |
| :--- | :--- | :--- |
| **Technical Specification** | [docs/architecture/spec.md](docs/architecture/spec.md) | 6-engine requirements, execution models, API contracts, verification |
| **Mathematical Foundations** | [docs/architecture/math.md](docs/architecture/math.md) | Two's complement, Iron Law, CPI, AMAT, 3C misses, GEMM, quantization, Roofline, Horowitz 45nm energy |
| **Repository Structure** | [docs/architecture/structure.md](docs/architecture/structure.md) | Modular-monolith directory layout & dependency boundaries |
| **Windows Setup Guide** | [docs/architecture/setup.md](docs/architecture/setup.md) | Local Windows 11 toolchain setup |
| **ADR-001: Workload IR** | [docs/decisions/adr-001-workload-ir.md](docs/decisions/adr-001-workload-ir.md) | Unified Workload IR lowering to RV32I and Systolic Array |
| **ADR-002: Metric Epistemology** | [docs/decisions/adr-002-metric-epistemology.md](docs/decisions/adr-002-metric-epistemology.md) | Strict separation of simulated time, analytical energy, and host wall time |
