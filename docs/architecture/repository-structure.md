# AETHER — Repository Structure & Engineering Conventions

**Document ID:** `ARCH-001`  
**Architecture Style:** Modular Monolith (Python Simulation Core + FastAPI Backend + React/TypeScript Studio)

---

## 1. Canonical Directory Tree

```text
aether/
├── apps/
│   ├── web/                          # React + TypeScript + Plotly + Tailwind CSS (Engine 06 UI)
│   └── api/                          # FastAPI + Pydantic backend & SQLite experiment store
│
├── core/                             # Pure Python simulation core (zero web/API dependencies)
│   ├── __init__.py
│   ├── isa/                          # RISC-V RV32I (+ optional RV32M) definitions & loader
│   │   ├── instructions.py
│   │   ├── assembler.py
│   │   └── elf_loader.py
│   ├── cpu/                          # Engine 01: Processor simulator
│   │   ├── registers.py
│   │   ├── decoder.py
│   │   ├── alu.py
│   │   ├── single_cycle.py
│   │   ├── multi_cycle.py
│   │   ├── pipeline.py
│   │   └── hazards.py
│   ├── memory/                       # Engine 02: Memory hierarchy simulator
│   │   ├── cache.py
│   │   ├── replacement.py
│   │   ├── hierarchy.py
│   │   └── memory.py
│   ├── workloads/                    # Engine 03: AI workload & quantization engine
│   │   ├── matrix.py
│   │   ├── neural_network.py
│   │   └── quantization.py
│   ├── accelerator/                  # Engine 04: Hardware accelerator simulator
│   │   ├── processing_element.py
│   │   ├── systolic_array.py
│   │   └── scheduler.py
│   └── metrics/                      # Engine 05: Performance, energy & statistics
│       ├── performance.py
│       ├── energy.py
│       ├── statistics.py
│       └── profiles/                 # Versioned YAML analytical energy cost tables
│
├── hardware/                         # Reserved for Phase 2 (AETHER 2.0): SystemVerilog + Verilator
│   └── README.md
│
├── experiments/                      # Reproducible experiment definitions & outputs
│   ├── configurations/               # YAML experiment manifests (version-controlled)
│   ├── benchmarks/                   # Executable benchmark scripts & sweeps
│   └── results/                      # Local SQLite DB & traces (gitignored except published CSVs)
│
├── tests/                            # Automated verification suite (pytest)
│   ├── unit/                         # Fast unit tests per module
│   ├── integration/                  # Cross-engine tests (CPU+Cache, CPU+MMIO+Accelerator)
│   └── validation/                   # ISA compliance, Spike trace diff, NumPy/PyTorch checks
│
├── research/                         # Academic research artifacts
│   ├── methodology/                  # Experimental protocols & assumptions
│   ├── datasets/                     # Dataset loaders / metadata (raw datasets gitignored)
│   ├── figures/                      # Publication-ready SVG/PDF/PNG plots
│   └── papers/                       # Technical report / paper drafts (LaTeX / Markdown)
│
├── docs/                             # Engineering documentation
│   ├── architecture/                 # Architecture specs & ADRs
│   ├── specifications/               # Formal TDS & versioned roadmaps
│   └── tutorials/                    # Setup guides & learning notes
│
├── scripts/                          # Utility scripts (trace diffing, figure generation)
├── .github/workflows/                # CI: pytest, mypy, ruff
├── pyproject.toml                    # Python project & dependency manifest (uv / pip)
├── README.md
└── LICENSE
```

---

## 2. Dependency Boundary Rules

To keep the simulator fast, testable, and ready for future RTL cosimulation, imports follow a strict one-way DAG:

1. `core/isa/` imports **nothing** from other `core/` packages.
2. `core/memory/` imports only standard library + `core/metrics/` types.
3. `core/cpu/` imports `core/isa/`, `core/memory/`, and `core/metrics/`.
4. `core/accelerator/` imports `core/memory/` and `core/metrics/`.
5. `core/workloads/` imports `core/isa/`, `numpy`, and (optionally) `torch`.
6. `core/` **never** imports `apps/api/` or `apps/web/`.
7. `apps/api/` imports `core/` and exposes Pydantic schemas over REST/SSE.
8. `apps/web/` communicates with `apps/api/` strictly through versioned JSON/SSE contracts (`/api/v1/`).

---

## 3. Git & Reproducibility Conventions

- **Branching:** `main` is always green (all unit + validation tests passing). Feature branches follow `feat/<engine>-<topic>`, `exp/<investigation>`, `docs/<topic>`, `fix/<issue>`.
- **Commit Messages:** Conventional Commits (`feat(cpu): implement RV32I B-type branch decoder`, `test(memory): add 4-way LRU conflict miss verification`).
- **Release Tags:** Semantic versioning aligned with milestones: `v0.1.0` (RV32I interpreter), `v0.2.0` (Pipeline + Memory), `v0.3.0` (Workloads + Accelerator), `v1.0.0` (Research Studio + Validated Study).
- **Large Artifacts:** Raw cycle traces (`.jsonl`, `.parquet`), local SQLite databases, and PyTorch dataset downloads are excluded via `.gitignore`; only YAML experiment manifests and final summary CSVs/figures are committed.
