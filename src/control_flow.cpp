#include "counters.hpp"
#include "warp.hpp"

namespace gpusim {

// Branch divergence: the lanes disagree about where to go next.
//
// The warp has ONE program counter, so it cannot be in two places at once. The
// hardware's answer is to execute both paths in sequence, masking off the
// lanes that did not take the path currently running, then restore the full
// mask at the point where control flow reconverges.
//
// The consequence: a divergent branch costs the sum of both paths, not the
// maximum. An if/else where each side is 100 instructions costs 200 cycles for
// a warp that splits, and every lane sits idle for half of them.
//
// This is the single most important performance characteristic of a SIMT
// machine and the one most often discovered too late.
void Warp::handle_control_flow(const Instruction& inst, Counters& counters) {
    if (inst.op == Op::Jump) {
        pc_ = static_cast<std::uint32_t>(inst.imm);
        return;
    }

    // Evaluate the predicate for every active lane, building the mask of lanes
    // that will FALL THROUGH (predicate true) versus those that will TAKE the
    // branch to imm (predicate false).
    ActiveMask fall_through;
    for (std::uint32_t lane = 0; lane < kWarpSize; ++lane) {
        if (active_.test(lane) && threads_[lane].preds[inst.pd]) {
            fall_through.set(lane);
        }
    }

    const ActiveMask taken = active_ & ~fall_through;

    // The uniform cases: every active lane agrees. No divergence, no stack
    // push, full mask preserved. This is the case a well-written kernel hits,
    // and it is worth counting separately so the ratio is visible.
    if (fall_through.none()) {
        counters.branches_uniform++;
        pc_ = static_cast<std::uint32_t>(inst.imm);
        return;
    }
    if (taken.none()) {
        counters.branches_uniform++;
        ++pc_;
        return;
    }

    // Genuine divergence. Push the deferred path so it runs after the current
    // one finishes, and continue with the fall-through lanes.
    //
    // Which path runs first does not affect correctness — both run before
    // reconvergence — but it does affect the trace, so the choice is fixed
    // here rather than left to iteration order. Determinism matters: step 8
    // diffs traces against a golden run.
    counters.branches_divergent++;
    divergence_stack_.push_back(
        DivergenceEntry{taken, {}, static_cast<std::uint32_t>(inst.imm), inst.join});

    active_ = fall_through;
    ++pc_;
}

void Warp::reconverge() {
    while (!divergence_stack_.empty() && pc_ == divergence_stack_.back().join) {
        auto& entry = divergence_stack_.back();
        if (entry.deferred.any()) {
            entry.arrived = active_;
            active_ = entry.deferred;
            entry.deferred.reset();
            pc_ = entry.target;
        } else {
            active_ |= entry.arrived;
            divergence_stack_.pop_back();
        }
    }
}

bool Warp::finish_path() {
    while (!divergence_stack_.empty()) {
        auto& entry = divergence_stack_.back();
        if (entry.deferred.any()) {
            active_ = entry.deferred;
            entry.deferred.reset();
            pc_ = entry.target;
            return true;
        }
        if (entry.arrived.any()) {
            active_ = entry.arrived;
            pc_ = entry.join;
            divergence_stack_.pop_back();
            return true;
        }
        divergence_stack_.pop_back();
    }
    done_ = true;
    active_.reset();
    return false;
}

}  // namespace gpusim
