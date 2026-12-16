# AETHER — Implementation Roadmap & Acceptance Test Suite

**Document ID:** `SPEC-002`  
**Horizon:** 6–9 Months across 4 Software Releases (`0.1` $\to$ `1.0`) + Hardware Transition (Phase 2+)

---

## 1. Release Overview

| Release | Duration | Primary Engineering Milestone | Core Deliverable |
| :--- | :---: | :--- | :--- |
| **`v0.1.0`** | 4–6 weeks | Working RV32I RISC-V Interpreter | Registers, decoder, ALU, memory, single-cycle core, trace log, Spike cross-check |
| **`v0.2.0`** | 6–8 weeks | 5-Stage Pipeline & Memory Hierarchy | Multi-cycle & 5-stage pipelined cores, hazards/forwarding, L1/L2 cache simulator, AMAT & 3C analysis |
| **`v0.3.0`** | 6–8 weeks | AI Workloads & Systolic Accelerator | GEMM, MNIST MLP, FP32/FP16/INT8 quantization, $N\times N$ systolic array, DMA/MMIO, analytical energy model |
| **`v1.0.0`** | 8–12 weeks | AETHER Research Studio & Validated Study | FastAPI + React/TS/Plotly 5-workspace Studio, full validation report, reproducible research experiments & paper draft |
| **`v2.0.0`** | Post-1.0 | RTL & FPGA Transition | SystemVerilog systolic array + Verilator differential cosimulation $\to$ FPGA prototype & hardware-vs-software error study |

---

## 2. First 30 Days — AETHER `0.1` Execution Plan

> **Guiding Rule:** Do not build the frontend before the processor core is verified and passing tests.

### Week 1 — Computer Architecture Foundation
- **Scope:** 32-bit two's-complement arithmetic utilities, `RegisterFile` (`x0`–`x31`, hardwired `x0 == 0`), Program Counter (`PC`), and RV32I instruction format decoder (R, I, S, B, U, J + sign extension).
- **Acceptance Tests (`AT-01.1`):**
  - Writing to `x0` leaves `x0 == 0`.
  - 32-bit unsigned/signed wraparound (`0xFFFFFFFF + 1 == 0x00000000`) matches RV32I spec.
  - Round-trip encode $\to$ decode tests pass for all 6 RV32I instruction formats including negative immediates.

### Week 2 — Instruction Execution
- **Scope:** `ALU` (`ADD`, `SUB`, `AND`, `OR`, `XOR`, `SLT`, `SLTU`, `SLL`, `SRL`, `SRA`), immediate ops (`ADDI`, `ANDI`, `ORI`, `XORI`, `SLTI`, `SLTIU`, `SLLI`, `SRLI`, `SRAI`), upper immediates (`LUI`, `AUIPC`), and single-cycle fetch-decode-execute loop.
- **Acceptance Tests (`AT-01.2`):**
  - Execute `addi x1, x0, 10; addi x2, x0, 20; add x3, x1, x2` $\implies$ `x1=10, x2=20, x3=30`.
  - Arithmetic right shift (`SRA`) preserves sign bit; logical right shift (`SRL`) zero-fills; shift amount uses only lower 5 bits (`rs2 & 0x1F`).
  - `SLT` (signed) vs. `SLTU` (unsigned) diverge correctly on `0xFFFFFFFF` vs. `0x00000001`.

### Week 3 — Memory & Control Flow
- **Scope:** Byte-addressable little-endian RAM, loads (`LB`, `LH`, `LW`, `LBU`, `LHU`), stores (`SB`, `SH`, `SW`), branches (`BEQ`, `BNE`, `BLT`, `BGE`, `BLTU`, `BGEU`), jumps (`JAL`, `JALR`), and clean halt (`ECALL`/`EBREAK`) + exception/bounds handling.
- **Acceptance Tests (`AT-01.3`):**
  - Execute a loop-based array sum / dot-product program that loads elements from memory, accumulates in registers, and writes the final sum back to memory.
  - Sign-extension vs. zero-extension verified for `LB`/`LBU` and `LH`/`LHU`.
  - `JALR` clears bit 0 of target address per RV32I specification.

### Week 4 — Independent Verification & Release `0.1`
- **Scope:** Structured execution trace output, lightweight assembler & ELF loader, comprehensive `pytest` suite, independent comparison against **Spike** (and/or **Ripes**), and documentation of instruction execution.
- **Acceptance Tests (`AT-01.4`):**
  - $\ge 90\%$ unit test coverage on `core/isa/` and `core/cpu/`.
  - 100% pass rate on base RV32I compliance programs (`rv32ui-p-*` user-mode integer subset) and zero-diff register trace against Spike on reference programs.
  - Tag `v0.1.0` on GitHub.

---

## 3. Acceptance Criteria for Releases `0.2`, `0.3`, and `1.0`

### Release `0.2` — Pipeline & Memory Hierarchy
- **`AT-02.1` (Pipeline Architectural Equivalence):** On all Week 3–4 test programs and randomized instruction sequences, `SingleCycleCPU`, `MultiCycleCPU`, and `PipelinedCPU` (with forwarding ON and OFF) produce bit-identical final register files and memory states.
- **`AT-02.2` (Exact Hazard Cycle Proofs):**
  - Back-to-back ALU RAW dependency: `0` stall cycles with forwarding ON; `2` stall cycles with forwarding OFF.
  - Load-use hazard (`LW x1, 0(x2); ADD x3, x1, x4`): exact `1`-cycle bubble inserted with forwarding ON.
  - Taken branch resolved in EX: exact `2`-cycle flush penalty counted in `control_flushes`.
- **`AT-02.3` (Cache Analytical Verification):**
  - Hand-calculated address streams (sequential stride, power-of-2 conflict thrashing, working-set overflow) match simulated hit/miss counts, writeback counts, and AMAT to exact integer/floating-point precision.
  - `LRU`, `FIFO`, and `RANDOM` (seeded) policies produce verified eviction traces.

### Release `0.3` — AI Workloads & Systolic Accelerator
- **`AT-03.1` (Matrix Multiplication Correctness):** Simulated RV32I/M GEMM ($16\times16, 32\times32, 64\times64$) produces bit-exact integer outputs compared to `numpy.matmul`.
- **`AT-03.2` (Quantized NN Inference):** Quantized MNIST MLP (`INT8`) runs end-to-end on the simulated architecture; simulated logits match Python/PyTorch quantized reference and report verified top-1 accuracy alongside `FP32` baseline.
- **`AT-03.3` (Systolic Array Verification):**
  - $2\times2$, $4\times4$, and $8\times8$ systolic arrays produce bit-exact GEMM results vs. NumPy across tiled and untiled matrix sizes.
  - Single-tile compute latency matches analytical $T = 2N + K - 2$ cycles (Output-Stationary) when DMA is ideal; DMA bandwidth limits visibly reduce PE utilization as predicted by the Roofline model.
- **`AT-03.4` (Metric Epistemology Gate):** `ExperimentResult` schema enforces distinct `sim_cycles`, `host_wall_time_ms`, and `energy_estimate.measurement_class == "analytical_estimate"`.

### Release `1.0` — AETHER Research Studio & Validated Study
- **`AT-1.0.1` (Studio Workspaces):** All 5 workspaces (Architecture Designer, Live Processor Execution, Memory Explorer, Accelerator Laboratory, Experiment Comparison) execute real backend simulations with zero mocked data.
- **`AT-1.0.2` (Reproducible Research Package):** All three core research investigations (plus the combined cross-layer study) execute end-to-end from versioned YAML manifests in `experiments/configurations/` and regenerate all figures/tables in `research/figures/`.
- **`AT-1.0.3` (Validation & Limitations Report):** Published `research/methodology/validation-and-limitations.md` documenting reference comparisons (Spike, NumPy, PyTorch, analytical models) and explicit model assumptions.

---

## 4. AETHER 1.0 Master Acceptance Checklist (0 / 8)

- [ ] **1. RV32I Instruction Interpreter:** Pass complete base RV32I instruction test suite & Spike cross-check.
- [ ] **2. Cycle-Accurate 5-Stage Pipeline:** Support forwarding, stalls, branches, and cycle-by-cycle tracing.
- [ ] **3. Configurable Memory Hierarchy:** Implement L1/L2 cache policies, latency modeling, AMAT, and counters.
- [ ] **4. AI Workload Suite:** Run reproducible GEMM, MNIST MLP, and quantized (`FP32`/`FP16`/`INT8`) workloads.
- [ ] **5. Systolic Array Simulator:** Support configurable $N\times N$ arrays, scheduling, DMA, and PE utilization.
- [ ] **6. Performance & Energy Analysis:** Produce repeatable CPI, IPC, throughput, and documented analytical energy estimates.
- [ ] **7. AETHER Research Studio:** Configure, step-execute, visualize, compare, and export experiments across 5 workspaces.
- [ ] **8. Independent Validation:** Document reference comparisons, experimental findings, and known model limitations.
