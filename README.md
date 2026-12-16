# AETHER — Computer Architecture Research Platform

> **Understanding. Simulating. Optimising. Engineering.**  
> An open-source, software-first research platform for simulating, profiling, and analysing RISC-V processors, memory hierarchies, and systolic-array accelerators on AI workloads — designed for clean evolution into FPGA hardware (SystemVerilog + Verilator).

---

## Status

**Phase:** Pre-Implementation Engineering Specification (`v0.1.0-spec`)  
No simulator code has been written yet; the repository currently establishes the formal Technical Design Specification, architecture boundaries, development environment, and acceptance test plan.

---

## Engineering Specification Suite

| Document | Path | Purpose |
| :--- | :--- | :--- |
| **Technical Design Specification (`TDS-001`)** | [TDS-001-technical-design-specification.md](docs/specifications/TDS-001-technical-design-specification.md) | Objectives, functional/non-functional requirements, 6-engine module specs, processor models, mathematical & energy models, API contracts, verification & research methodology |
| **Repository Structure (`ARCH-001`)** | [repository-structure.md](docs/architecture/repository-structure.md) | Canonical modular-monolith directory layout, dependency DAG rules, Git & reproducibility conventions |
| **Implementation Roadmap & Acceptance Tests (`SPEC-002`)** | [roadmap-and-acceptance-tests.md](docs/specifications/roadmap-and-acceptance-tests.md) | Releases `0.1` $\to$ `1.0`, First 30 Days (Week 1–4) execution plan, falsifiable acceptance tests, and 8-item AETHER 1.0 checklist |
| **Windows 11 Setup Guide (`TUT-001`)** | [dev-environment-windows.md](docs/tutorials/dev-environment-windows.md) | Lightweight native Windows 11 (Dell G7) setup using Python 3.13, `uv`, `pytest`, `mypy`, `ruff`, and optional validation tools |

---

## The Six Engineering Engines

1. **Engine 01 · CPU Simulator (`core/isa`, `core/cpu`):** RV32I (+ optional RV32M) single-cycle, multi-cycle, and 5-stage pipelined processor with hazard detection, forwarding, stalls, and branch flushing.
2. **Engine 02 · Memory Hierarchy (`core/memory`):** Configurable L1I/L1D, L2, optional L3, and Main RAM with LRU/FIFO/Random replacement, write policies, AMAT, and 3C miss classification.
3. **Engine 03 · AI Workload Engine (`core/workloads`):** Matrix multiplication ($16\times16 \to 256\times256$), MNIST MLP inference, and `FP32`/`FP16`/`INT8` quantization analysis.
4. **Engine 04 · Hardware Accelerator (`core/accelerator`):** Parameterized $N \times N$ systolic array (`2x2`, `4x4`, `8x8`, `16x16`), scheduling, scratchpads, DMA data movement, and MMIO host control.
5. **Engine 05 · Performance & Energy (`core/metrics`):** CPI, IPC, stall breakdown, throughput, PE utilization, Roofline metrics, and explicitly documented analytical energy models.
6. **Engine 06 · AETHER Research Studio (`apps/api`, `apps/web`):** FastAPI + React/TypeScript/Plotly environment with 5 workspaces (Architecture Designer, Live Processor Execution, Memory Explorer, Accelerator Laboratory, Experiment Comparison).

---

## Software-to-Hardware Evolution

- **AETHER 1.0 (Software Simulator):** Build and independently validate all six engines in Python; execute and publish controlled architectural experiments.
- **AETHER 2.0 (RTL & FPGA):** Translate the systolic array (and processor core) into SystemVerilog, verify cycle-by-cycle against the Python simulator via Verilator, and deploy to FPGA.
- **AETHER 3.0 (Hardware–Software Co-Design):** Compare physical FPGA measurements against software predictions and refine architectural models.
