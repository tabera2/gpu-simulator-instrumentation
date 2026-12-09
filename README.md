# GPU Simulator & Instrumentation — Run a Kernel on a Model You Built

An intermediate C++ systems project shaped like the GPU Development Tools work — the internal infrastructure that lets architects run real software on a chip that does not exist yet. You define a small SIMT instruction set, write a functional simulator that executes it correctly, then layer a timing model on top and instrument it with the counters that actually explain performance: warp divergence, memory coalescing, and occupancy. The payoff is the diagnosis loop. You take a kernel that runs at a fraction of its potential, read only the counters your simulator emits, form a hypothesis about which hardware resource is the bottleneck, fix the kernel, and watch the counter you predicted move. A Python harness drives the whole thing and diffs a run against a golden trace so a model regression fails immediately.

Idea: [KhwajaLabs Build](https://khwajalabs.com).

## Stack
- C++
- Python
- SIMT
- computer architecture
- simulation
- pytest

## Build and run

Use Make and a C++17 compiler. Run these commands from the project directory.

```sh
make
./build/gpusim kernels/saxpy.asm --threads 33 --counters
./build/gpusim kernels/stride1.asm --threads 32 --json
./build/gpusim kernels/stride32.asm --threads 32 --json
./build/gpusim kernels/even_odd.asm --threads 32 --json
```

With Python and pytest installed, run `make test`. The suite checks full and
partial warps, contiguous and strided memory accesses, and uniform and divergent
branches. The worked histogram diagnosis describes a separate workload whose
kernel and hardware measurements are unavailable here.

## Kernel format

Write one instruction per line. Commas are optional, `#` starts a comment, and
a label ending in `:` names the next instruction. Register `r0` reads as zero.
Memory addresses are byte offsets and initially read as zero. Arithmetic uses
32-bit integer registers. Examples of memory operands include
`load r2, r1, 4` and `store r1, 4, r2`.

A branch such as `branch p0, alternate, join` jumps to `alternate` when
`p0` is false and falls through otherwise. Use the optional join label where
both paths reconverge. Without a join, divergent paths run separately through
exit or the end of the program.

The CLI uses the existing counter-based timing estimate. It runs warps in
sequence and does not model scheduling or report occupancy. The standalone
`tools/diff_trace.py` compares trace files supplied by the caller.
