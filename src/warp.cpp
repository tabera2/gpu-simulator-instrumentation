#include "warp.hpp"

#include "counters.hpp"
#include "memory.hpp"

namespace gpusim {
namespace {

// Registers use 32-bit two's-complement arithmetic with wraparound.
std::int32_t register_value(std::uint32_t bits) {
    constexpr auto max = std::numeric_limits<std::int32_t>::max();
    if (bits <= static_cast<std::uint32_t>(max)) {
        return static_cast<std::int32_t>(bits);
    }
    return static_cast<std::int32_t>(static_cast<std::int64_t>(bits) - (1LL << 32));
}

}  // namespace

Warp::Warp(std::uint32_t, std::uint32_t base_tid, std::uint32_t thread_count)
    : base_tid_(base_tid) {
    // A warp launched with fewer than 32 live threads — the tail of a block
    // whose size is not a multiple of the warp size — starts partially masked.
    //
    // Those masked lanes are not free. The warp still issues, still occupies a
    // scheduler slot, and still takes the same number of cycles. A kernel
    // launched with 33 threads costs two full warps, and the second one does
    // 1/32nd of the useful work. The counters in step 6 make that visible
    // rather than leaving it as folklore.
    for (std::uint32_t lane = 0; lane < kWarpSize; ++lane) {
        active_.set(lane, base_tid + lane < thread_count);
    }

    for (std::uint32_t lane = 0; lane < kWarpSize; ++lane) {
        threads_[lane].regs[0] = 0;  // r0 is hardwired to zero
    }
}

bool Warp::step(const std::vector<Instruction>& program, Memory& mem,
                Counters& counters) {
    if (done_) {
        return false;
    }
    reconverge();
    while (pc_ >= program.size()) {
        if (!finish_path()) {
            return false;
        }
        reconverge();
    }

    const Instruction& inst = program[pc_];

    // One instruction issue, regardless of how many lanes are active.
    //
    // This is the accounting decision that makes divergence cost visible. A
    // warp with 1 active lane issues exactly as many instructions as one with
    // 32 — the difference is entirely in useful work done, not cycles spent.
    counters.instructions_issued++;
    counters.lanes_active += active_.count();
    counters.lane_slots += kWarpSize;
    if (!divergence_stack_.empty()) {
        counters.divergent_lane_cycles += kWarpSize - active_.count();
    }
    if (inst.op == Op::Exit) {
        return finish_path();
    }

    // Control flow is handled at warp granularity, before the per-lane pass,
    // because it modifies the mask and the PC rather than any lane's registers.
    if (inst.op == Op::Branch || inst.op == Op::Jump) {
        handle_control_flow(inst, counters);
        return !done_;
    }

    // Memory operations need the whole warp's addresses at once to model
    // coalescing, so they are also handled at warp granularity. Step 4.
    if (inst.op == Op::Load || inst.op == Op::Store) {
        handle_memory(inst, mem, counters);
        ++pc_;
        return true;
    }

    for (std::uint32_t lane = 0; lane < kWarpSize; ++lane) {
        if (active_.test(lane)) {
            execute_lane(inst, lane, mem, counters);
        }
    }

    ++pc_;
    return true;
}

void Warp::execute_lane(const Instruction& inst, std::uint32_t lane, Memory&,
                        Counters&) {
    ThreadState& t = threads_[lane];

    switch (inst.op) {
        case Op::Li:
            t.regs[inst.rd] = inst.imm;
            break;
        case Op::And:
            t.regs[inst.rd] = t.regs[inst.rs1] & t.regs[inst.rs2];
            break;
        case Op::Add:
            t.regs[inst.rd] = register_value(static_cast<std::uint32_t>(t.regs[inst.rs1]) +
                                             static_cast<std::uint32_t>(t.regs[inst.rs2]));
            break;
        case Op::Mul:
            t.regs[inst.rd] = register_value(static_cast<std::uint32_t>(t.regs[inst.rs1]) *
                                             static_cast<std::uint32_t>(t.regs[inst.rs2]));
            break;
        case Op::Fma:
            t.regs[inst.rd] = register_value(
                static_cast<std::uint32_t>(t.regs[inst.rd]) +
                static_cast<std::uint32_t>(t.regs[inst.rs1]) *
                    static_cast<std::uint32_t>(t.regs[inst.rs2]));
            break;
        case Op::SetLt:
            t.preds[inst.pd] = t.regs[inst.rs1] < t.regs[inst.rs2];
            break;
        case Op::TidX:
            t.regs[inst.rd] =
                register_value(base_tid_ + lane);
            break;
        case Op::Exit:
        case Op::Nop:
        default:
            break;
    }

    // r0 stays zero no matter what was written to it. Cheaper to enforce here
    // than to special-case every write, and it matches how real ISAs define a
    // hardwired zero register.
    t.regs[0] = 0;
}

}  // namespace gpusim
