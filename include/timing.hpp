#pragma once

#include <algorithm>
#include <cstdint>

#include "counters.hpp"

namespace gpusim {

// The timing model. Deliberately separate from execution.
//
// The rule this file exists to enforce: NOTHING here may change a computed
// result. The timing model reads counters and produces a cycle estimate. It
// never writes a register, never touches memory, never influences the mask.
//
// Why that boundary matters: if timing could affect results, a bug in the
// cycle model would produce wrong ANSWERS, not just wrong predictions. You
// would then be unable to trust the functional simulator — the one thing that
// must be exactly right — because of a defect in the part that is only ever
// approximate.
//
// Keeping them separate means a timing bug is always a wrong number in a
// report, never a wrong result in a computation.
struct TimingParams {
    std::uint32_t alu_latency = 4;
    std::uint32_t memory_latency = 400;   // cycles to DRAM, uncached
    std::uint32_t issue_interval = 1;     // cycles between warp issues
    std::uint32_t warps_per_core = 32;    // scheduler slots available
};

class TimingModel {
public:
    explicit TimingModel(TimingParams p) : p_(p) {}

    // Estimate total cycles from the counters of a completed run.
    //
    // This is a first-order model and its assumptions are stated rather than
    // buried, because a model whose assumptions are invisible gets trusted
    // beyond its accuracy:
    //
    //   1. Warps are independent and the scheduler always has one ready if any
    //      exists. Real schedulers stall for reasons this ignores.
    //   2. Memory latency is a constant. There is no queueing model, so
    //      bandwidth saturation is not represented at all.
    //   3. ALU throughput is one warp-instruction per issue interval.
    //
    // Assumption 2 is the one that breaks first. A kernel that saturates
    // memory bandwidth will be predicted far too fast, because this model
    // hides latency that real hardware cannot hide. Step 7 shows exactly that
    // case rather than pretending it does not exist.
    std::uint64_t estimate_cycles(const Counters& c) const {
        const std::uint64_t issue_cycles =
            c.instructions_issued * p_.issue_interval;

        // Memory latency is hidden when other warps are ready to run. With
        // enough resident warps, the core issues from another while one waits.
        //
        // The hiding factor is capped at the number of scheduler slots: you
        // cannot hide latency behind warps that do not exist.
        const std::uint64_t exposed_memory_latency =
            (c.memory_transactions * p_.memory_latency) /
            std::max<std::uint32_t>(1, p_.warps_per_core);

        return issue_cycles + exposed_memory_latency;
    }

private:
    TimingParams p_;
};

}  // namespace gpusim
