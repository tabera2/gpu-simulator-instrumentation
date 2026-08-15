#pragma once

#include <cstdint>
#include <string>

namespace gpusim {

// The instrumentation interface.
//
// The design rule: every counter must answer a question someone actually asks.
// It is easy to count what is convenient — instructions retired, cycles
// elapsed, bytes touched — and produce a report full of numbers nobody can act
// on.
//
// Each raw counter here exists to be a numerator or a denominator in a derived
// metric below. A counter with no partner is either already actionable or it
// does not belong.
struct Counters {
    // Issue side
    std::uint64_t instructions_issued = 0;
    std::uint64_t lanes_active = 0;   // summed across issued instructions
    std::uint64_t lane_slots = 0;     // instructions_issued * warp size

    // Control flow
    std::uint64_t branches_uniform = 0;
    std::uint64_t branches_divergent = 0;
    std::uint64_t divergent_lane_cycles = 0;

    // Memory
    std::uint64_t memory_instructions = 0;
    std::uint64_t memory_transactions = 0;
    std::uint64_t memory_transactions_ideal = 0;
    std::uint64_t memory_lanes = 0;

    // ---- Derived metrics: the numbers a person actually reads ----

    // Fraction of paid-for lane slots that did useful work.
    //
    // The single most informative number in this struct. Below about 0.5,
    // something is structurally wrong: divergence, a partially filled tail
    // warp, or a launch configuration that does not match the problem.
    double lane_utilization() const {
        return lane_slots == 0
                   ? 0.0
                   : static_cast<double>(lanes_active) /
                         static_cast<double>(lane_slots);
    }

    // Fraction of branches that split the warp.
    double divergence_rate() const {
        const std::uint64_t total = branches_uniform + branches_divergent;
        return total == 0 ? 0.0
                          : static_cast<double>(branches_divergent) /
                                static_cast<double>(total);
    }

    // How close memory access came to the minimum traffic it needed.
    //
    // 1.0 is perfectly coalesced. 0.0625 means sixteen times the necessary
    // traffic, which is the stride-32 case from step 4.
    double coalescing_efficiency() const {
        return memory_transactions == 0
                   ? 1.0
                   : static_cast<double>(memory_transactions_ideal) /
                         static_cast<double>(memory_transactions);
    }

    // Memory transactions per issued instruction. High values mean the kernel
    // is memory bound regardless of how efficient each access is.
    double memory_intensity() const {
        return instructions_issued == 0
                   ? 0.0
                   : static_cast<double>(memory_transactions) /
                         static_cast<double>(instructions_issued);
    }

    std::string report() const;
};

}  // namespace gpusim
