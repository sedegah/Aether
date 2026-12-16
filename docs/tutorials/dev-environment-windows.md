# AETHER — Windows 11 Development Environment Setup (Dell G7)

**Document ID:** `TUT-001`  
**Target Workstation:** Windows 11 (Dell G7)  
**Design Goal:** Lightweight, native Windows development for the core Python simulator — **no mandatory Docker or WSL** required for Releases `0.1`–`0.3`.

---

## 1. Verified Pre-Installed Toolchain

The following tools are already installed and verified on your workstation:

| Tool | Installed Version | Role in AETHER |
| :--- | :--- | :--- |
| **Git** | `2.56.1.windows.1` | Version control & experiment commit provenance |
| **Python** | `3.13.17` | Core simulator (`core/`), FastAPI backend (`apps/api/`), testing |
| **uv** | `0.13.9` | Fast, deterministic Python virtual environments & lockfile management |
| **Node.js** | `v26.13.1` | React + TypeScript Research Studio (`apps/web/`, Release `1.0`) |
| **npm** | `11.20.0` | Frontend package management (`apps/web/`, Release `1.0`) |

---

## 2. Phase-by-Phase Environment Initialization

### Step 1: Initialize Git & Python Environment (Release 0.1)
When ready to begin Week 1 implementation, run in PowerShell from `C:\Users\sedki\Desktop\AETHER`:

```powershell
# 1. Initialize Git repository
git init -b main

# 2. Create a local virtual environment with uv (deterministic & isolated)
uv venv .venv

# 3. Activate the virtual environment in PowerShell
.\.venv\Scripts\Activate.ps1
```

### Step 2: Core Dependencies (`pyproject.toml` baseline)
Keep Release `0.1` dependencies minimal so the simulator stays fast and transparent:
- **Runtime (Release 0.1–0.2):** Standard library + `pydantic>=2.10`, `pyyaml>=6.0`, `pyelftools>=0.31` (for ELF loading).
- **Numerical & AI Workloads (Release 0.3):** `numpy>=2.1`, `torch` (CPU wheel by default; optional CUDA wheel if you want GPU-accelerated reference model training on the Dell G7's NVIDIA GPU — note that **all AETHER architecture simulations run deterministically on CPU**).
- **Backend API (Release 1.0):** `fastapi`, `uvicorn[standard]`.
- **Developer & Quality Tools (Day 1):** `pytest`, `pytest-cov`, `mypy`, `ruff`.

```powershell
# Install project in editable mode with dev tools once pyproject.toml is created
uv sync --dev
```

### Step 3: Verification Commands (Daily Workflow)
```powershell
# Run automated test suite with coverage
uv run pytest --cov=core --cov-report=term-missing

# Static type checking (strict)
uv run mypy core

# Linting & formatting
uv run ruff check core tests
uv run ruff format --check core tests
```

---

## 3. VS Code Recommended Setup

Recommended extensions for AETHER development on Windows 11:
- **Python** (`ms-python.python`) & **Pylance** (`ms-python.vscode-pylance`) — select `.venv\Scripts\python.exe` as interpreter.
- **Ruff** (`charliermarsh.ruff`) — instant linting and formatting on save.
- **RISC-V Support** (`zhwu95.riscv`) — syntax highlighting for `.s` assembly test kernels.
- **Even Better TOML** & **YAML** — for `pyproject.toml` and `experiments/configurations/*.yaml`.

---

## 4. Independent Reference Tools (Validation Only)

You do **not** need these on Day 1, and you do **not** need Docker or WSL for day-to-day coding. Introduce them only when running independent validation checks:

1. **Ripes (Native Windows Desktop App):** Ideal for visually cross-checking small RV32I programs, 5-stage pipeline hazards, and cache behavior side by side with AETHER during Releases `0.1` and `0.2`.
2. **WSL2 (Ubuntu) — Optional for Validation & Phase 2 RTL:** When you reach Release `0.1` Week 4 (official `riscv-tests` + **Spike** trace comparison) and Phase 2 (**Verilator** SystemVerilog cosimulation), install `spike`, `riscv64-unknown-elf-gcc`, and `verilator` inside a lightweight WSL2 Ubuntu instance. All validation scripts in `tests/validation/` will skip cleanly when WSL tools are absent and run automatically when available.
