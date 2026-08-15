#pragma once

#include <array>
#include <cstdint>

namespace gpusim {

// Warp size, fixed at 32 to match the hardware this models.
//
// This is a constant rather than a runtime parameter because nearly every
// interesting behaviour in the machine — divergence, coalescing, occupancy —
// is defined in terms of it. Making it configurable would mean every one of
// those became a special case, and the point of the model is to make them
// visible, not general.
inline constexpr std::uint32_t kWarpSize = 32;

enum class Op : std::uint8_t {
    Nop,
    Add,      // rd = rs1 + rs2
    Mul,      // rd = rs1 * rs2
    Fma,      // rd = rs1 * rs2 + rd
    Load,     // rd = mem[rs1 + imm]
    Store,    // mem[rs1 + imm] = rs2
    SetLt,    // pd = rs1 < rs2      (writes a predicate register)
    Branch,   // if !pd, jump to imm
    Jump,     // unconditional jump to imm
    TidX,     // rd = thread index within the block
    Exit,
};

// One instruction. Fixed 8-byte encoding so the fetch stage's cost is constant
// and the trace format is trivially diffable.
struct Instruction {
    Op op;
    std::uint8_t rd;
    std::uint8_t rs1;
    std::uint8_t rs2;
    std::uint8_t pd;   // predicate register index, for SetLt / Branch
    std::int32_t imm;
};

// Per-thread architectural state.
//
// Note what a "thread" is here: a lane within a warp, not an OS thread. All 32
// lanes of a warp share one program counter and execute the same instruction
// in the same cycle. That single fact is what makes this a SIMT machine rather
// than 32 independent scalar cores, and it is the source of both its
// efficiency and its most important failure mode — divergence, in step 3.
struct ThreadState {
    std::array<std::int32_t, 16> regs{};
    std::array<bool, 4> preds{};
};

}  // namespace gpusim
