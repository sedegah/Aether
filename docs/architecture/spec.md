# AETHER — Technical Design Specification (TDS-001)

**Document ID:** `TDS-001`  
**Project:** AETHER — Computer Architecture Research Platform  
**Version:** `1.0.0-spec`  
**Status:** Baseline Engineering Specification (Pre-Implementation)  
**Target Software Release:** AETHER 1.0 (Python Simulation Core + FastAPI + React/TypeScript Studio)  
**Future Hardware Target:** AETHER 2.0 (SystemVerilog + Verilator / FPGA)

---

## 1. Project Objectives & Research Scope

### 1.1 Problem Statement
Modern AI workloads are increasingly constrained not by raw arithmetic peak throughput alone, but by the interaction between **instruction execution**, **memory hierarchy locality**, **parallel dataflow scheduling**, **data movement**, and **energy cost**. A general-purpose processor can stall waiting for data (the *memory wall*), while a specialized systolic-array accelerator can lose its theoretical speedup to DMA transfer overhead or poor Processing Element (PE) utilization on small or irregular matrices.

**AETHER** is an open-source, software-first computer architecture research platform designed to simulate, profile, and experimentally analyze these trade-offs end to end — and to serve as the golden software specification for a subsequent FPGA hardware implementation (AETHER 2.0).

### 1.2 Core Engineering Principles
1. **First-Principles Implementation:** All six engines (RISC-V core, memory hierarchy, workload engine, systolic array accelerator, metrics/energy model, Research Studio) are built from scratch. External simulators (`Spike`, `QEMU`, `gem5`, `Verilator`, `Timeloop`) are used strictly as **independent verification oracles and conceptual benchmarks**, never wrapped as AETHER's execution engine.
2. **Strict Metric Epistemology:**
   - **Simulated Time** (`sim_cycles`, derived `sim_time_ns` at nominal clock $f_{\text{clk}}$) and **Host Wall-Clock Time** (`host_wall_time_ms`) are separate strongly typed fields and shall never be conflated.
   - **Energy Modeling** distinguishes explicitly between *simulated analytical estimates* (AETHER 1.0), *calibrated estimates* (post-RTL/synthesis), and *physical hardware measurements* (AETHER 2.0+ FPGA).
3. **Deterministic Reproducibility:** Every run is governed by an immutable `ExperimentConfig` + software Git SHA + PRNG seed. Identical configurations must yield bit-exact architectural states and performance counters.
4. **Hardware Continuity:** Core state boundaries (pipeline latches, memory request/response ports, MMIO accelerator control registers, cycle traces) mirror synthesizable hardware interfaces so SystemVerilog modules can replace Python backends behind the same verification harness.

---

## 2. Functional & Non-Functional Requirements

### 2.1 Functional Requirements

| ID | Engine | Requirement |
| :--- | :--- | :--- |
| **FR-01** | **01 · CPU** | Implement full unprivileged **RV32I** base integer ISA (32 $\times$ 32-bit registers with `x0` hardwired to `0`, R/I/S/B/U/J formats, exact 32-bit two's-complement wraparound, little-endian byte-addressable memory). |
| **FR-02** | **01 · CPU** | Support optional **RV32M** integer multiply/divide extension (`MUL`, `MULH`, `DIV`, `REM`) as a toggleable architectural parameter so scalar CPU baselines can be studied with and without hardware multiplication. |
| **FR-03** | **01 · CPU** | Support three selectable execution models over the same ISA: **Single-Cycle**, **Multi-Cycle**, and **Five-Stage Pipelined** (`IF`, `ID`, `EX`, `MEM`, `WB`) with configurable forwarding, hazard detection, stall insertion, and branch flushing. |
| **FR-04** | **02 · Memory** | Implement a configurable multi-level memory hierarchy: **L1I/L1D**, **L2**, optional **L3**, and **Main Memory (RAM)** with configurable capacity, line size, associativity ($1$-way to fully associative), replacement (`LRU`, `FIFO`, `RANDOM`), and write policy (`WRITE_THROUGH`, `WRITE_BACK`, write-allocate / no-write-allocate). |
| **FR-05** | **02 · Memory** | Return exact stall latency cycles to the CPU/DMA on every access and compute hit/miss counts, hit/miss ratios, AMAT, writebacks, memory traffic (bytes), and 3C miss classification (Compulsory, Capacity, Conflict). |
| **FR-06** | **03 · Workloads** | Provide three core reproducible AI workloads: **Matrix Multiplication** ($16\times16$ through $256\times256$; naive, loop-reordered, tiled), **Neural Network Inference** (MLP on MNIST), and **Quantized Inference** (`FP32` reference, `FP16` where supported, `INT8` quantized) with accuracy vs. efficiency tracking. |
| **FR-07** | **04 · Accelerator** | Simulate a configurable $N \times N$ **Systolic Array** ($2\times2$, $4\times4$, $8\times8$, $16\times16$) with PE-level MAC execution, input/weight/output scheduling (Output-Stationary and Weight-Stationary), local scratchpad buffers, DMA transfer latency, and MMIO host control. |
| **FR-08** | **05 · Metrics & Energy** | Collect CPI, IPC, total simulated cycles, throughput, stall breakdown, cache metrics, PE utilization, data movement volume, and analytical energy breakdown ($E_{\text{compute}}, E_{\text{memory}}, E_{\text{communication}}$). |
| **FR-09** | **06 · Research Studio** | Provide five dedicated interactive workspaces: **Architecture Designer**, **Live Processor Execution**, **Memory Explorer**, **Accelerator Laboratory**, and **Experiment Comparison** with CSV/JSON/LaTeX export. |

### 2.2 Non-Functional Requirements

| ID | Category | Target | Verification Method |
| :--- | :--- | :--- | :--- |
| **NFR-01** | **ISA Correctness** | 100% pass rate on RV32I base test suite and Spike cross-check | Automated `pytest` validation suite |
| **NFR-02** | **Determinism** | Bit-identical registers, memory, and counters across repeated runs | SHA-256 state hash regression test |
| **NFR-03** | **Simulation Speed** | $\ge 50\text{k}$ inst/s (single-cycle); $\ge 10\text{k}$ cycles/s (5-stage pipeline) in pure Python | Benchmark regression test on Windows 11 |
| **NFR-04** | **Modularity** | Modular monolith: `core/` has zero imports from `apps/api/` or `apps/web/` | Import boundary check in CI |
| **NFR-05** | **Type Safety & Coverage** | `mypy --strict` clean on `core/`; $\ge 90\%$ unit test coverage on `core/` | CI quality gates |
| **NFR-06** | **Hardware Parity** | `CycleTrace` and `SimulatorBackend` protocol compatible with Verilator RTL cosim | Differential testbench (Phase 2) |

---

## 3. System Architecture & Module Specifications

AETHER uses a **modular monolithic architecture** (no microservices). All simulation logic lives in `core/` and is executable headlessly via CLI/Python scripts or via the FastAPI service in `apps/api/`.

```mermaid
flowchart TD
    subgraph Studio["Engine 06 · AETHER Research Studio"]
        WEB["apps/web (React · TypeScript · Plotly · Tailwind)"]
        API["apps/api (FastAPI · Pydantic · SQLite)"]
        WEB <-->|"REST + SSE"| API
    end

    subgraph Core["AETHER Simulation Core (core/)"]
        EXP["Experiment Config & Runner"]
        CPU["01 · CPU Engine\n(core/isa + core/cpu)"]
        MEM["02 · Memory Engine\n(core/memory)"]
        WKL["03 · AI Workload Engine\n(core/workloads)"]
        ACC["04 · Accelerator Engine\n(core/accelerator)"]
        MET["05 · Performance & Energy Engine\n(core/metrics)"]

        EXP --> WKL
        WKL --> CPU
        WKL --> ACC
        CPU <-->|"Fetch / Load / Store"| MEM
        CPU <-->|"MMIO Control"| ACC
        ACC <-->|"DMA Transfers"| MEM
        CPU --> MET
        MEM --> MET
        ACC --> MET
    end

    API <--> EXP
    MET --> API
```

### 3.1 Detailed Module Specifications

#### `core/isa/` — RISC-V Instruction Definitions
- `instructions.py`: Enums for `Opcode`, `Format` (R/I/S/B/U/J), `Mnemonic`, `AluOp`, and immutable `DecodedInstruction` dataclass.
- `assembler.py`: Lightweight two-pass RV32I/M assembler supporting labels, `.text`/`.data`, and standard pseudo-instructions (`nop`, `li`, `mv`, `j`, `ret`) for zero-dependency test and kernel generation.
- `elf_loader.py`: Parses 32-bit little-endian RISC-V ELF binaries into a `ProgramImage` (text/data segments, entry PC, symbol map).

#### `core/cpu/` — Engine 01: Processor Simulator
- `registers.py`: `RegisterFile` (32 $\times$ 32-bit unsigned ints; `x0` immutable `0`; masked to `0xFFFFFFFF`; read/write access counters).
- `decoder.py`: Bit-exact 32-bit instruction field extraction (`opcode`, `rd`, `funct3`, `rs1`, `rs2`, `funct7`, sign-extended `imm`).
- `alu.py`: Pure 32-bit arithmetic, logical, comparison (`SLT`/`SLTU`), shift (`SLL`/`SRL`/`SRA`), and optional RV32M multiply/divide operations.
- `single_cycle.py`: `SingleCycleCPU` — executes 1 instruction per cycle (`CPI = 1.0` with ideal memory); serves as golden architectural oracle.
- `multi_cycle.py`: `MultiCycleCPU` — finite-state machine stepping each instruction through `IF -> ID -> EX -> [MEM] -> [WB]` (3–5 cycles per instruction depending on opcode) to compare CPI/clock trade-offs.
- `pipeline.py`: `PipelinedCPU` — 5-stage overlapped pipeline with explicit `IFID`, `IDEX`, `EXMEM`, `MEMWB` latches updated in reverse stage order (`WB -> MEM -> EX -> ID -> IF`) each clock tick.
- `hazards.py`: `ForwardingUnit` (EX/MEM $\to$ EX, MEM/WB $\to$ EX), `HazardDetectionUnit` (load-use 1-cycle bubble, memory stall freeze), and `BranchPredictor` (`StaticNotTaken`, `TwoBitBHT`).

#### `core/memory/` — Engine 02: Memory Hierarchy Simulator
- `memory.py`: `MainMemory` byte-addressable backing store with configurable base access latency and burst cycles per word, plus MMIO address-range routing.
- `replacement.py`: Pluggable replacement policy strategies (`LRUPolicy`, `FIFOPolicy`, `RandomPolicy`).
- `cache.py`: `CacheLevel` (sets, ways, line size, tag/valid/dirty bits, write-through/write-back, write-allocate/no-write-allocate, hit/miss/eviction counters).
- `hierarchy.py`: `MemoryHierarchy` wiring `L1I`, `L1D`, optional `L2`, optional `L3`, `MainMemory`, and an optional shadow-tag 3C miss classifier.

#### `core/workloads/` — Engine 03: AI Workload Engine
- `matrix.py`: GEMM workload generator ($16\times16$ to $256\times256$) with naive $(i,j,k)$, loop-reordered $(i,k,j)$, and cache-tiled schedules, plus NumPy reference verification.
- `neural_network.py`: Compact MNIST MLP (input $\to$ FC + ReLU $\to$ FC $\to$ logits) exported from PyTorch into AETHER memory images, with top-1 accuracy evaluation.
- `quantization.py`: Symmetric/asymmetric affine quantization (`FP32` reference $\to$ `FP16` / `INT8`), scale/zero-point computation, and quantization error (MSE, SQNR, $\Delta\text{Acc}$).

#### `core/accelerator/` — Engine 04: Hardware Accelerator Simulator
- `processing_element.py`: `ProcessingElement` modeling a single MAC unit (`a_in`, `b_in`, `psum_in`, registered pass-through `a_out`, `b_out`, `psum_out`, active/idle cycle tracking).
- `systolic_array.py`: $N \times N$ PE grid (`2x2`, `4x4`, `8x8`, `16x16`) supporting Output-Stationary (OS) and Weight-Stationary (WS) dataflows, plus local SRAM scratchpad accounting.
- `scheduler.py`: Tiles arbitrary $M \times K \times N$ GEMM problems onto an $N_{\text{arr}} \times N_{\text{arr}}$ array, orchestrates input skewing (fill), steady compute, drain, and DMA bursts.

#### `core/metrics/` — Engine 05: Performance & Energy Engine
- `performance.py`: Computes CPI, IPC, total simulated cycles, stall attribution, throughput (GOPS / ops per cycle), memory traffic, and Roofline coordinates.
- `energy.py`: Evaluates analytical energy consumption from hardware activity counters using versioned YAML technology profiles.
- `statistics.py`: Parameter sweep aggregation, confidence/sensitivity bounds, and CSV/JSON/LaTeX table exporters.

---

## 4. Processor Execution Models

All three processor models share the exact same `core/isa/` decoder, `RegisterFile`, and `ALU`, guaranteeing identical architectural semantics while differing in microarchitectural timing:

| Model | Timing Behavior | Ideal CPI | Hazard Handling | Primary Research Use |
| :--- | :--- | :---: | :--- | :--- |
| **Single-Cycle** | Entire instruction completes in 1 cycle (+ memory stall if enabled) | $1.0$ | None required | Golden ISA oracle & functional validation against Spike |
| **Multi-Cycle** | FSM takes 3 cycles (branch), 4 cycles (ALU/store/jump), or 5 cycles (load) | $\approx 3.8\text{–}4.2$ | None (non-overlapped) | Baseline illustrating instruction-level latency before pipelining |
| **5-Stage Pipelined** | Overlaps `IF`, `ID`, `EX`, `MEM`, `WB` across up to 5 instructions | $1.0$ (ideal), $>1.0$ with hazards | Forwarding (toggleable), load-use stall, branch flush, cache stalls | Core architecture experiments (RQ1, RQ4, CPU baseline for RQ2/RQ5) |

---

## 5. Mathematical Models & Explicit Assumptions

### 5.1 Processor Throughput
$$\text{CPI} = \frac{N_{\text{cycles}}}{N_{\text{retired}}}, \qquad \text{IPC} = \frac{1}{\text{CPI}}$$
$$\text{CPI}_{\text{pipeline}} = 1 + \text{CPI}_{\text{load-use}} + \text{CPI}_{\text{control-flush}} + \text{CPI}_{\text{L1I-stall}} + \text{CPI}_{\text{L1D-stall}}$$

### 5.2 Memory Hierarchy (AMAT)
For a single-level cache backed by main memory:
$$\text{AMAT} = T_{\text{hit,L1}} + R_{\text{miss,L1}} \times P_{\text{miss,L1}}$$
For a multi-level hierarchy (L1 $\to$ L2 $\to$ RAM):
$$\text{AMAT} = T_{\text{hit,L1}} + R_{\text{miss,L1}} \times \left( T_{\text{hit,L2}} + R_{\text{miss,L2}} \times P_{\text{RAM}} \right)$$

### 5.3 Systolic Array Analytical Baseline & Utilization
For an $N \times N$ Output-Stationary systolic array computing a single $N \times N \times K$ tile without DMA stalls:
$$T_{\text{tile,compute}} = (2N - 1) + K - 1 \quad \text{cycles (skew fill + steady + drain)}$$
$$\text{PE Utilization} = \frac{\sum_{t=1}^{T_{\text{total}}} N_{\text{active\_PE}}(t)}{N^2 \cdot T_{\text{total}}}$$
End-to-end accelerator latency explicitly adds data movement:
$$T_{\text{acc,total}} = T_{\text{mmio\_setup}} + T_{\text{dma\_load}} + T_{\text{compute\_tiles}} + T_{\text{dma\_store}} - T_{\text{overlap}}$$
where $T_{\text{overlap}} = 0$ without double-buffering and $T_{\text{overlap}} > 0$ when double-buffering is enabled.

### 5.4 Analytical Energy Model
$$E_{\text{total}} = E_{\text{compute}} + E_{\text{memory}} + E_{\text{communication}}$$
- $E_{\text{compute}} = \sum_{op} N_{op} \cdot e_{op}$ (ALU ops, INT8/INT16/INT32 MACs, register file accesses)
- $E_{\text{memory}} = N_{\text{L1}} e_{\text{L1}} + N_{\text{L2}} e_{\text{L2}} + N_{\text{SRAM}} e_{\text{SRAM}} + N_{\text{DRAM}} e_{\text{DRAM}}$
- $E_{\text{communication}} = B_{\text{on-chip}} e_{\text{noc/byte}} + B_{\text{off-chip}} e_{\text{io/byte}}$
- **Assumptions & Limitations:** Default energy constants ($e_{op}, e_{\text{mem}}$) are drawn from Horowitz (ISSCC 2014, 45nm CMOS) and documented in `core/metrics/profiles/`. Static leakage is modeled optionally as $P_{\text{static}} \cdot T_{\text{sim}}$. All energy outputs carry `measurement_class: "analytical_estimate"`.

---

## 6. Core Data Structures

```python
@dataclass(frozen=True, slots=True)
class MemoryAccess:
    address: int
    size: Literal[1, 2, 4]
    is_write: bool
    write_data: int = 0
    source: Literal["IF", "MEM", "DMA"] = "MEM"

@dataclass(frozen=True, slots=True)
class MemoryResult:
    data: int
    stall_cycles: int
    hit_level: Literal["L1I", "L1D", "L2", "L3", "DRAM", "MMIO"]

@dataclass(frozen=True, slots=True)
class CycleTraceEvent:
    sim_cycle: int
    stages: dict[str, int | None]        # {"IF": pc, "ID": pc, "EX": pc, "MEM": pc, "WB": pc}
    stalled: bool
    flushed: bool
    forwarding_events: tuple[str, ...]
    mem_events: tuple[str, ...]
    reg_write: tuple[int, int] | None    # (rd, new_value)
```

---

## 7. API Contracts (`apps/api/`)

All API payloads are validated with Pydantic v2 and served under `/api/v1/`:

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/experiments` | Submit an `ExperimentConfig`; returns `experiment_id` and starts execution. |
| `GET` | `/api/v1/experiments` | List historical experiments with filtering by workload, CPU model, or tag. |
| `GET` | `/api/v1/experiments/{id}` | Retrieve full `ExperimentResult` (`sim_metrics`, `energy_estimate`, `accuracy_metrics`, `host_metrics`). |
| `GET` | `/api/v1/experiments/{id}/trace` | Paginated `CycleTraceEvent` stream (`?start_cycle=0&limit=200`) for Workspace B/D inspection. |
| `POST` | `/api/v1/sessions` | Create an interactive step-by-step execution session (load assembly/workload). |
| `POST` | `/api/v1/sessions/{sid}/step` | Advance interactive session by `N` cycles (`N=1` for single-step) and return live state. |
| `POST` | `/api/v1/experiments/compare` | Compare 2–8 experiment IDs and return normalized comparison tables & Plotly series. |
| `GET` | `/api/v1/experiments/{id}/export` | Download reproducible experiment bundle (`format=json|csv|latex`). |

---

## 8. Testing & Independent Verification Methodology

| Component | Unit & Integration Tests | Independent Oracle / Reference |
| :--- | :--- | :--- |
| **RV32I Decoder & ALU** | Exhaustive edge-case tests (overflow, sign extension, `x0` immutability, shifts by 0/31) | RISC-V Unprivileged ISA Spec |
| **Single-Cycle Core** | Official `rv32ui-p-*` user-mode test suite + hand-written programs | **Spike** (`riscv-isa-sim`) / **Ripes** trace comparison |
| **5-Stage Pipeline** | Targeted hazard microbenchmarks (RAW, load-use, branch taken/not-taken, back-to-back stalls) | Equivalence check vs. `SingleCycleCPU` final state + manual cycle-count proofs |
| **Memory Hierarchy** | Analytical access-sequence tests (thrashing, associativity conflict, LRU vs. FIFO, dirty writeback) | Hand-calculated AMAT & miss counts; optional cross-check vs. **Cachegrind / gem5** |
| **Matrix & NN Workloads** | Bit-exact integer GEMM verification; quantized MLP accuracy evaluation | **NumPy** & **PyTorch** reference implementations |
| **Systolic Array** | Tile scheduling, PE utilization, and output matrix equivalence across $2\times2, 4\times4, 8\times8$ | Mathematical GEMM reference + analytical cycle formula $T = 2N + K - 2$ |
| **RTL Transition (Phase 2)** | Cycle-by-cycle differential testbench (10,000+ randomized instructions) | **Verilator** compiled SystemVerilog vs. Python `core/` |

---

## 9. Research Investigations & Experimental Methodology

Every experiment follows a controlled one-factor-at-a-time (OFAT) or full-factorial sweep design stored in `experiments/configurations/*.yaml`:

1. **Investigation 1 — Memory Bottlenecks in AI Workloads:** Sweep L1D capacity (`4 KB`, `16 KB`, `64 KB`), line size (`16 B`, `32 B`, `64 B`), associativity (`1`, `2`, `4`, `8`), replacement (`LRU`, `FIFO`, `RANDOM`), and loop tiling on GEMM ($16\times16 \to 256\times256$) and MNIST MLP inference.
2. **Investigation 2 — Hardware Acceleration Trade-offs:** Sweep systolic array dimensions ($2\times2$, $4\times4$, $8\times8$), dataflow (OS vs. WS), and DMA bandwidth against scalar RV32I and RV32IM baselines to identify exact break-even matrix sizes and PE utilization curves.
3. **Investigation 3 — Precision vs. Efficiency:** Compare `FP32` reference, `FP16`, and `INT8` quantized inference across model sizes to map the Accuracy–Cycles–Energy Pareto frontier.
4. **Combined Cross-Layer Investigation (Distinctive Contribution):** Evaluate whether cache configuration and quantization precision shift the optimal systolic array size — connecting memory hierarchy, numerical precision, and accelerator sizing in a single validated framework.

---

## 10. Versioned Development Milestones

See [roadmap-and-acceptance-tests.md](file:///c:/Users/sedki/Desktop/AETHER/docs/specifications/roadmap-and-acceptance-tests.md) for the complete release schedule (`0.1` $\to$ `0.2` $\to$ `0.3` $\to$ `1.0`), the First 30 Days Week 1–4 execution plan, and the 8-item AETHER 1.0 acceptance criteria.
