# AETHER — Mathematical Foundations & Analytical Models (`MATH-001`)

**Document ID:** `MATH-001`  
**Version:** `1.0.0-spec`  
**Companion To:** [TDS-001-technical-design-specification.md](TDS-001-technical-design-specification.md)

---

## 1. Purpose

Every simulation counter, architectural trade-off, and research claim in AETHER rests on explicit mathematical models. This document derives the equations implemented across all six engines, states their assumptions, and provides worked examples so that simulator outputs can be independently verified by hand.

---

## 2. Binary Representation & Modular Arithmetic (`core/isa`, `core/cpu`)

A RISC-V RV32I processor operates on fixed-width $W = 32$-bit words. Unlike Python's arbitrary-precision integers, hardware registers wrap modulo $2^{32}$.

### 2.1 Unsigned and Two's-Complement Interpretation
Given a 32-bit vector $b = (b_{31}, b_{30}, \dots, b_0) \in \{0, 1\}^{32}$:

$$U(b) = \sum_{i=0}^{31} b_i 2^i \in [0,\; 2^{32}-1]$$

$$S(b) = -b_{31} 2^{31} + \sum_{i=0}^{30} b_i 2^i \in [-2^{31},\; 2^{31}-1]$$

Converting between unsigned and signed views in software:

$$S(u) = \begin{cases} u & \text{if } u < 2^{31} \\ u - 2^{32} & \text{if } u \ge 2^{31} \end{cases}, \qquad U(s) = s \bmod 2^{32}$$

### 2.2 Modular Wraparound & Bitwise Identities
All 32-bit register writes occur in the ring $\mathbb{Z}/2^{32}\mathbb{Z}$:

$$\text{ADD}(a, b) = (a + b) \bmod 2^{32}, \qquad \text{SUB}(a, b) = (a - b) \bmod 2^{32}$$

Because addition and subtraction in two's complement are identical to unsigned modular arithmetic, a single hardware adder handles both signed and unsigned `ADD`/`SUB`. The signed/unsigned distinction matters only for:
- **Comparisons:** `SLT` compares $S(a) < S(b)$; `SLTU` compares $U(a) < U(b)$.
- **Right Shifts:** `SRL` (logical) shifts in zeros ($U(a) \gg k$); `SRA` (arithmetic) replicates the sign bit $b_{31}$ ($\lfloor S(a) / 2^k \rfloor$ in two's complement), where $k = b \bmod 32$ (lower 5 bits only).

### 2.3 Sign Extension of Immediates
For a $k$-bit signed immediate $x \in [0, 2^k - 1]$ (e.g., $k = 12$ for I/S-type, $k = 13$ for B-type, $k = 21$ for J-type):

$$\text{sext}_k(x) = \begin{cases} x & \text{if } x < 2^{k-1} \\ x - 2^k & \text{if } x \ge 2^{k-1} \end{cases}$$

---

## 3. Processor Performance & Pipeline Equations (`core/cpu`)

### 3.1 The Iron Law of Processor Performance
Simulated execution time $T_{\text{sim}}$ at a nominal clock frequency $f_{\text{clk}}$ (period $T_{\text{clk}} = 1 / f_{\text{clk}}$) is:

$$T_{\text{sim}} = N_{\text{inst}} \times \text{CPI} \times T_{\text{clk}} = \frac{N_{\text{cycles}}}{f_{\text{clk}}}$$

where:
- $N_{\text{inst}}$ = number of retired (completed) instructions
- $N_{\text{cycles}}$ = total simulated clock cycles (`sim_cycles`)
- $\text{CPI} = \dfrac{N_{\text{cycles}}}{N_{\text{inst}}}$ (Cycles Per Instruction) and $\text{IPC} = \dfrac{1}{\text{CPI}}$ (Instructions Per Cycle)

> **Epistemic Boundary:** $T_{\text{sim}}$ is derived from `sim_cycles` and a declared architectural $f_{\text{clk}}$. It is **never** measured with Python's `time.perf_counter()`, which measures only `host_wall_time_ms`.

### 3.2 Pipelined CPI Decomposition
An ideal scalar 5-stage pipeline retires 1 instruction per cycle after fill ($\text{CPI}_{\text{ideal}} = 1.0$). Real hazards and memory stalls add additive penalty terms:

$$\text{CPI}_{\text{pipeline}} = 1 + \text{CPI}_{\text{load-use}} + \text{CPI}_{\text{data}} + \text{CPI}_{\text{control}} + \text{CPI}_{\text{L1I}} + \text{CPI}_{\text{L1D}}$$

Specifically, for control hazards (branches):

$$\text{CPI}_{\text{control}} = f_{\text{branch}} \times R_{\text{mispred}} \times P_{\text{flush}}$$

where $f_{\text{branch}}$ is the fraction of dynamic instructions that are branches, $R_{\text{mispred}}$ is the branch misprediction rate, and $P_{\text{flush}}$ is the flush penalty in cycles ($P_{\text{flush}} = 2$ when resolved in the `EX` stage).

### 3.3 Worked Example: Pipeline Stall Impact
Suppose a loop executes $N_{\text{inst}} = 10{,}000$ instructions with:
- $15\%$ branches, $20\%$ misprediction rate, $P_{\text{flush}} = 2$ cycles $\implies \text{CPI}_{\text{control}} = 0.15 \times 0.20 \times 2 = 0.06$
- $10\%$ load-use hazards (1-cycle bubble with forwarding ON) $\implies \text{CPI}_{\text{load-use}} = 0.10 \times 1 = 0.10$
- Memory stalls contributing $\text{CPI}_{\text{mem}} = 0.34$

Then:
$$\text{CPI}_{\text{pipeline}} = 1 + 0.10 + 0.06 + 0.34 = 1.50 \implies \text{IPC} = 0.667, \quad N_{\text{cycles}} \approx 15{,}000$$

---

## 4. Memory Hierarchy & Cache Mathematics (`core/memory`)

### 4.1 Address Decomposition
For a 32-bit byte-addressed memory and a cache with:
- Total capacity $C$ (bytes)
- Cache line (block) size $B$ (bytes)
- Associativity $A$ (ways per set; $A = 1$ is direct-mapped, $A = C/B$ is fully associative)

The number of cache lines and sets are:

$$N_{\text{lines}} = \frac{C}{B}, \qquad N_{\text{sets}} = \frac{C}{B \cdot A}$$

Every 32-bit address is partitioned into three contiguous bitfields:

$$b_{\text{offset}} = \log_2(B), \qquad b_{\text{index}} = \log_2(N_{\text{sets}}), \qquad b_{\text{tag}} = 32 - b_{\text{index}} - b_{\text{offset}}$$

Bit extraction for address $a$:

$$\text{offset} = a \bmod B, \qquad \text{index} = \left\lfloor \frac{a}{B} \right\rfloor \bmod N_{\text{sets}}, \qquad \text{tag} = \left\lfloor \frac{a}{B \cdot N_{\text{sets}}} \right\rfloor$$

### 4.2 Average Memory Access Time (AMAT)
For a single cache level backed by main memory:

$$\text{AMAT} = T_{\text{hit,L1}} + R_{\text{miss,L1}} \times P_{\text{miss,L1}}$$

For a multi-level hierarchy (L1 $\to$ L2 $\to$ Main RAM):

$$\text{AMAT} = T_{\text{hit,L1}} + R_{\text{miss,L1}} \times \left(T_{\text{hit,L2}} + R_{\text{local,L2}} \times P_{\text{RAM}}\right)$$

where:
- **Local miss rate** $R_{\text{local,L2}} = \dfrac{\text{L2 misses}}{\text{L2 accesses}}$
- **Global miss rate** $R_{\text{global,L2}} = \dfrac{\text{L2 misses}}{\text{Total CPU memory accesses}} = R_{\text{miss,L1}} \times R_{\text{local,L2}}$

Memory-stall contribution to processor CPI:

$$\text{CPI}_{\text{mem}} = R_{\text{miss,L1I}} \cdot P_{\text{L1I}} + f_{\text{load/store}} \cdot R_{\text{miss,L1D}} \cdot P_{\text{L1D}}$$

### 4.3 Formal 3C Miss Classification
Given an address trace $\mathcal{T}$ executed on target cache $(C, B, A)$, AETHER classifies total misses $M_{\text{total}}$ using two shadow caches with identical line size $B$:
1. **Compulsory (Cold) Misses ($M_{\text{comp}}$):** Misses on an infinite-capacity cache ($\infty, B, \infty$) — first-ever access to each unique cache line.
2. **Capacity Misses ($M_{\text{cap}}$):** Extra misses on a fully-associative cache of equal capacity $(C, B, C/B)$ with LRU:
   $$M_{\text{cap}} = M_{\text{FA}}(C, B) - M_{\text{comp}}$$
3. **Conflict Misses ($M_{\text{conf}}$):** Extra misses caused by limited set-associativity $A$:
   $$M_{\text{conf}} = M_{\text{total}}(C, B, A) - M_{\text{FA}}(C, B)$$

Therefore: $M_{\text{total}} = M_{\text{comp}} + M_{\text{cap}} + M_{\text{conf}}$.

---

## 5. AI Workloads: GEMM, Tiling & Quantization (`core/workloads`)

### 5.1 Matrix Multiplication Complexity & Cache Tiling
For $C_{M \times N} = A_{M \times K} B_{K \times N}$:

$$C_{i,j} = \sum_{k=0}^{K-1} A_{i,k} \cdot B_{k,j}$$

- **Compute work:** $M N K$ Multiply-Accumulate (MAC) operations $= 2 M N K$ arithmetic ops.
- **Data footprint:** $(MK + KN + MN) \cdot s$ bytes, where $s$ is element byte width ($s=4$ for `FP32`/`INT32`, $s=2$ for `FP16`, $s=1$ for `INT8`).
- **Naive DRAM traffic** (when matrices exceed L1D capacity): each element of $B$ is reloaded for every row of $A$, yielding $\Theta(M N K \cdot s)$ bytes transferred — Operational Intensity $I \approx \mathcal{O}(1)$ ops/byte.
- **Cache-Tiled (Blocked) DRAM traffic** with square tile size $T$ chosen so three tiles fit in L1D ($3 T^2 s \le C_{\text{L1D}}$):
  $$B_{\text{tiled}} \approx \left(\frac{M N K}{T} + \frac{M N K}{T} + M N\right) \cdot s = \Theta\!\left(\frac{M N K \cdot s}{T}\right)$$
  Tiling increases Operational Intensity by a factor of $\sim T$:
  $$I_{\text{tiled}} = \frac{2 M N K}{B_{\text{tiled}}} \approx \frac{T}{s} \quad \text{ops/byte}$$

### 5.2 Neural Network Inference (MLP)
For an $L$-layer Multi-Layer Perceptron with input $a^{(0)} \in \mathbb{R}^{d_0}$:

$$z^{(\ell)} = W^{(\ell)} a^{(\ell-1)} + b^{(\ell)}, \qquad a^{(\ell)} = \phi\!\left(z^{(\ell)}\right), \qquad \ell = 1, \dots, L$$

with ReLU activation $\phi(x) = \max(0, x)$ on hidden layers and $\arg\max_i z_i^{(L)}$ at the output layer. Total MACs per inference: $\sum_{\ell=1}^{L} d_\ell \cdot d_{\ell-1}$.

### 5.3 Post-Training Quantization (`FP32` $\to$ `INT8` / `INT4`)
Affine quantization maps a real value $r \in [r_{\min}, r_{\max}]$ to a $b$-bit integer $q \in [q_{\min}, q_{\max}]$ using scale $S \in \mathbb{R}_{>0}$ and integer zero-point $Z$:

$$S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}, \qquad q = \text{clip}\!\left(\text{round}\!\left(\frac{r}{S}\right) + Z,\; q_{\min},\; q_{\max}\right)$$

Dequantization reconstructs $\hat{r} = S(q - Z)$. For **symmetric quantization** (common for weights), $Z = 0$ and $S = \dfrac{\max(|r_{\min}|, |r_{\max}|)}{2^{b-1} - 1}$.

#### Integer-Only Quantized Matrix Multiplication
Given $r_1 = S_1(q_1 - Z_1)$, $r_2 = S_2(q_2 - Z_2)$, and output $r_3 = S_3(q_3 - Z_3)$:

$$q_3 = Z_3 + \text{round}\!\left( \underbrace{\frac{S_1 S_2}{S_3}}_{M} \sum_{k=0}^{K-1} (q_{1,k} - Z_1)(q_{2,k} - Z_2) \right)$$

Because the inner sum runs entirely in 32-bit integer arithmetic (`INT8` $\times$ `INT8` $\to$ `INT32` accumulator) and $M = 2^{-n} M_0$ is applied via integer multiply + bit-shift, quantized inference executes natively on RV32I/M and AETHER's integer systolic array with zero floating-point hardware.

#### Quantization Quality Metrics
- **Mean Squared Error:** $\text{MSE} = \dfrac{1}{n}\sum_{i=1}^n (r_i - \hat{r}_i)^2$
- **Signal-to-Quantization-Noise Ratio (dB):**
  $$\text{SQNR} = 10 \log_{10}\!\left(\frac{\sum_{i=1}^n r_i^2}{\sum_{i=1}^n (r_i - \hat{r}_i)^2}\right)$$
- **Accuracy Drop:** $\Delta \text{Acc} = \text{Acc}_{\text{FP32}} - \text{Acc}_{\text{quant}}$

---

## 6. Systolic Array, Roofline & Amdahl's Law (`core/accelerator`)

### 6.1 Systolic Array Wavefront Timing
Consider an $N \times N$ **Output-Stationary (OS)** systolic array computing an $M \times K \times N_{\text{out}}$ GEMM:

- **Number of output tiles:**
  $$N_{\text{tiles}} = \left\lceil \frac{M}{N} \right\rceil \times \left\lceil \frac{N_{\text{out}}}{N} \right\rceil$$
- **Per-tile compute cycles** (skew fill + steady-state streaming + drain):
  $$T_{\text{fill}} = N - 1, \qquad T_{\text{steady}} = K, \qquad T_{\text{drain}} = N - 1$$
  $$T_{\text{tile,compute}} = (N - 1) + K + (N - 1) = 2N + K - 2$$

- **Average PE Utilization:**
  $$U_{\text{PE}} = \frac{\sum_{t=1}^{T_{\text{total}}} N_{\text{active\_PE}}(t)}{N^2 \cdot T_{\text{total}}} = \frac{M \cdot N_{\text{out}} \cdot K}{N^2 \cdot T_{\text{total}}}$$

> **Why bigger isn't always better:** If $M = N_{\text{out}} = 4$ and $K = 4$, a $4\times4$ array achieves $T_{\text{tile}} = 2(4) + 4 - 2 = 10$ cycles ($U_{\text{PE}} = \frac{64}{16 \times 10} = 40\%$), whereas an $8\times8$ array leaves 75% of its PEs permanently idle on that tile ($T_{\text{tile}} = 2(8) + 4 - 2 = 18$ cycles, $U_{\text{PE}} = \frac{64}{64 \times 18} = 5.6\%$).

### 6.2 End-to-End Offload Latency & Amdahl's Law
With DMA bus bandwidth $\beta_{\text{bus}}$ (bytes/cycle):

$$T_{\text{DMA}} = \frac{B_{\text{in}} + B_{\text{out}}}{\beta_{\text{bus}}}$$

- **Without double-buffering:** $T_{\text{acc,total}} = T_{\text{MMIO}} + T_{\text{DMA,in}} + T_{\text{compute}} + T_{\text{DMA,out}}$
- **With double-buffering (compute/DMA overlap):**
  $$T_{\text{acc,total}} = T_{\text{MMIO}} + T_{\text{DMA,tile}_0} + \sum_{t=1}^{N_{\text{tiles}}-1} \max\!\left(T_{\text{tile,compute}},\; T_{\text{DMA,tile}_t}\right) + T_{\text{tile,compute}} + T_{\text{DMA,out}}$$

Net speedup over the scalar RISC-V CPU:

$$S_{\text{net}} = \frac{T_{\text{CPU}}}{T_{\text{acc,total}}}$$

The **break-even problem size** $(M^*, N^*, K^*)$ is the smallest dimension where $S_{\text{net}} > 1$.

### 6.3 The Roofline Model
Given accelerator peak throughput $P_{\text{peak}} = 2 N^2 \cdot f_{\text{clk}}$ (ops/sec) and off-chip memory bandwidth $\beta_{\text{DRAM}}$ (bytes/sec), the maximum attainable throughput at Operational Intensity $I$ (ops/byte) is:

$$P_{\text{attainable}}(I) = \min\!\left(P_{\text{peak}},\; I \times \beta_{\text{DRAM}}\right)$$

The **ridge point** separating memory-bound from compute-bound regimes is:

$$I^* = \frac{P_{\text{peak}}}{\beta_{\text{DRAM}}}$$

- If $I < I^*$: workload is **memory-bound** (increasing array size $N$ yields zero speedup).
- If $I \ge I^*$: workload is **compute-bound** (increasing $N$ or $f_{\text{clk}}$ improves throughput).

---

## 7. Analytical Energy & Efficiency Models (`core/metrics`)

### 7.1 Energy Decomposition
AETHER models total energy as:

$$E_{\text{total}} = E_{\text{compute}} + E_{\text{memory}} + E_{\text{communication}} + E_{\text{static}}$$

where:

$$E_{\text{compute}} = \sum_{op} N_{op} \cdot e_{op}$$

$$E_{\text{memory}} = N_{\text{reg}} e_{\text{reg}} + N_{\text{L1}} e_{\text{L1}} + N_{\text{L2}} e_{\text{L2}} + N_{\text{SRAM}} e_{\text{SRAM}} + N_{\text{DRAM}} e_{\text{DRAM}}$$

$$E_{\text{communication}} = B_{\text{on-chip}} \cdot e_{\text{noc/byte}} + B_{\text{off-chip}} \cdot e_{\text{io/byte}}, \qquad E_{\text{static}} = P_{\text{static}} \cdot T_{\text{sim}}$$

### 7.2 Reference Cost Profile (Horowitz, ISSCC 2014 — 45nm CMOS)
All default energy constants in `core/metrics/profiles/horowitz_45nm.yaml` trace to published 45nm CMOS measurements (Mark Horowitz, *"Computing's Energy Problem"*, ISSCC 2014):

| Operation / Access | Reference Energy (pJ) | Relative Cost (vs. 8-bit Add) |
| :--- | :---: | :---: |
| 8-bit Integer Add | $0.03\text{ pJ}$ | $1\times$ |
| 32-bit Integer Add | $0.10\text{ pJ}$ | $3.3\times$ |
| 8-bit Integer Multiply | $0.20\text{ pJ}$ | $6.7\times$ |
| 32-bit Integer Multiply | $3.10\text{ pJ}$ | $103\times$ |
| 32-bit FP Multiply | $3.70\text{ pJ}$ | $123\times$ |
| 8 KB SRAM Read (32-bit) | $5.0\text{–}10.0\text{ pJ}$ | $\sim 250\times$ |
| Off-Chip DRAM Read (32-bit) | $640\text{ pJ}$ | $\sim 21{,}300\times$ |

> **Core Insight:** Moving a single 32-bit word from off-chip DRAM consumes roughly **$3{,}200\times$ more energy** than performing an 8-bit multiply. This is why memory hierarchy optimization and systolic data reuse dominate AI accelerator efficiency.

### 7.3 Composite Efficiency Metrics
- **Energy-Delay Product (EDP):** $\text{EDP} = E_{\text{total}} \times T_{\text{sim}}$ (lower is better; penalizes slow low-power designs equally with fast high-energy designs).
- **Energy-Delay-Squared Product ($\text{ED}^2\text{P}$):** $\text{ED}^2\text{P} = E_{\text{total}} \times T_{\text{sim}}^2$ (weights latency more heavily).
- **Energy Efficiency:** $\eta = \dfrac{N_{\text{ops}}}{E_{\text{total}}}$ (GOPS/W, since $1\text{ J/s} = 1\text{ W}$).

---

## 8. Statistical Aggregation & Experimental Rigor

### 8.1 Geometric Mean for Speedups
When summarizing speedup ratios $S_1, S_2, \dots, S_m$ across $m$ benchmarks, AETHER uses the **geometric mean** (Fleming & Wallace, *CACM* 1986), never the arithmetic mean, because arithmetic means of normalized ratios depend on which baseline is chosen:

$$\bar{S}_{\text{geom}} = \left(\prod_{i=1}^{m} S_i\right)^{1/m} = \exp\!\left(\frac{1}{m}\sum_{i=1}^{m} \ln S_i\right)$$

### 8.2 Pareto Optimality
For multi-objective studies (e.g., minimizing `sim_cycles`, minimizing `estimated_energy_pj`, and maximizing `accuracy`), configuration $x$ **Pareto-dominates** $y$ if $x$ is at least as good as $y$ on every objective and strictly better on at least one. AETHER's Experiment Comparison workspace highlights the non-dominated **Pareto frontier** across precision, cache, and accelerator sweeps.
