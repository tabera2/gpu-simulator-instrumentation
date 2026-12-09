#pragma once

#include <bitset>
#include <vector>

#include "isa.hpp"

namespace gpusim {

// The set of lanes currently executing. A zero bit means that lane is masked
// off: it still occupies its slot in the warp and still costs a cycle, but its
// results are discarded.
//
// This is the single most important object in the simulator. Almost every
// performance question — divergence, utilization, occupancy — is a question
// about how many bits in this mask are set, averaged over time.
using ActiveMask = std::bitset<kWarpSize>;

class Memory;
struct Counters;

class Warp {
public:
    Warp(std::uint32_t id, std::uint32_t base_tid, std::uint32_t thread_count);

    // Execute one instruction across all active lanes. Returns false when the
    // warp has exited.
    bool step(const std::vector<Instruction>& program, Memory& mem,
              Counters& counters);

    bool done() const noexcept { return done_; }
    std::uint32_t pc() const noexcept { return pc_; }
    const ActiveMask& active() const noexcept { return active_; }

private:
    void handle_control_flow(const Instruction& inst, Counters& counters);
    void handle_memory(const Instruction& inst, Memory& mem, Counters& counters);
    bool finish_path();
    void reconverge();
    void execute_lane(const Instruction& inst, std::uint32_t lane, Memory& mem,
                      Counters& counters);

    std::uint32_t base_tid_;
    std::uint32_t pc_{0};
    bool done_{false};

    ActiveMask active_;
    std::array<ThreadState, kWarpSize> threads_{};

    // The reconvergence stack, used in step 3. Declared here so the shape of
    // the class is visible from the start: divergence is not a feature bolted
    // on later, it is intrinsic to how a SIMT machine executes.
    struct DivergenceEntry {
        ActiveMask deferred;
        ActiveMask arrived;
        std::uint32_t target;
        std::uint32_t join;
    };
    std::vector<DivergenceEntry> divergence_stack_;
};

}  // namespace gpusim
