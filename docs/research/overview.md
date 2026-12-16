# AETHER Research Plan

Three core investigations and one cross-layer synthesis study:

1. **Memory Bottlenecks in AI Workloads (`RQ1`):** Impact of L1/L2 capacity, line size, associativity, replacement policy (`LRU`, `FIFO`, `RANDOM`), and loop tiling on GEMM and MLP inference.
2. **Hardware Acceleration Trade-offs (`RQ2`, `RQ5`):** Comparing $2\times2$, $4\times4$, and $8\times8$ systolic arrays vs. scalar RISC-V (`SingleCycle`, `MultiCycle`, `Pipelined`) across matrix sizes and DMA bandwidths, including break-even thresholds and PE utilization.
3. **Precision vs. Efficiency (`RQ3`):** `FP32` vs. `FP16` vs. `INT8` trade-offs in numerical error (MSE, SQNR), inference accuracy, simulated cycles, and analytical energy.
4. **Cross-Layer Co-Design:** Evaluating how cache configuration and numerical precision shift the optimal systolic array dimension.
