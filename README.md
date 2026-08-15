# NVIDIA | GPU Simulator & Instrumentation — Run a Kernel on a Model You Built

An intermediate C++ systems project shaped like the GPU Development Tools work — the internal infrastructure that lets architects run real software on a chip that does not exist yet. You define a small SIMT instruction set, write a functional simulator that executes it correctly, then layer a timing model on top and instrument it with the counters that actually explain performance: warp divergence, memory coalescing, and occupancy. The payoff is the diagnosis loop. You take a kernel that runs at a fraction of its potential, read only the counters your simulator emits, form a hypothesis about which hardware resource is the bottleneck, fix the kernel, and watch the counter you predicted move. A Python harness drives the whole thing and diffs a run against a golden trace so a model regression fails immediately.

Built step-by-step with [KhwajaLabs Build](https://khwajalabs.com).

## Stack
- C++
- Python
- SIMT
- computer architecture
- simulation
- pytest
