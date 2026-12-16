# AETHER — Repository Structure

```text
aether/
├── apps/
│   ├── web/                 # React + TypeScript + Vite + Tailwind + Plotly
│   └── api/                 # FastAPI + Pydantic + SQLAlchemy + Alembic
├── engine/
│   ├── isa/                 # RV32I/M definitions, decoder, encoder, assembler
│   ├── cpu/                 # RegisterFile, ALU, SingleCycle, MultiCycle, Pipeline, Hazards
│   ├── memory/              # RAM, Cache, Replacement, Hierarchy, 3C Shadow Analyzer
│   ├── accelerator/         # ProcessingElement, SystolicArray, Scheduler, DMA
│   ├── workloads/           # Workload IR, RV32I Lowering, Matrix, MLP, Quantization
│   ├── metrics/             # Performance, Roofline, Analytical Energy
│   └── experiments/         # Experiment Runner & Sweep Engine
├── shared/
│   └── schemas/             # Shared Pydantic v2 data contracts
├── tests/
│   ├── unit/
│   ├── integration/
│   └── validation/
├── docs/
│   ├── architecture/        # spec.md, math.md, structure.md, roadmap.md, setup.md
│   ├── research/            # Research methodology & studies
│   └── decisions/           # Architecture Decision Records (ADRs)
├── infrastructure/
│   └── docker/              # Dockerfiles for API & Web
├── docker-compose.yml
├── pyproject.toml
└── README.md
```
