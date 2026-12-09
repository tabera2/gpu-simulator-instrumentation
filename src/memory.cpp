#include "memory.hpp"

#include <algorithm>
#include <set>

#include "warp.hpp"

#include "counters.hpp"

namespace gpusim {

// Memory is served in fixed-size transactions. A warp issues 32 addresses at
// once, and the hardware coalesces them: addresses falling in the same
// transaction-sized block are served together.
//
// This single mechanism accounts for most of the difference between a fast
// kernel and a slow one, and the ratio is enormous:
//
//   Consecutive access  — 32 lanes read words 0..31, all inside two 64-byte
//                         blocks. Cost: 2 transactions.
//   Stride-32 access    — 32 lanes read words 0, 32, 64, ... Every address is
//                         in a different block. Cost: 32 transactions.
//
// Same instruction, same number of lanes, same total bytes requested by the
// program — sixteen times the memory traffic. The kernel source looks nearly
// identical in the two cases, which is why this needs a counter rather than
// code review.
inline constexpr std::uint32_t kTransactionBytes = 64;

void Warp::handle_memory(const Instruction& inst, Memory& mem,
                         Counters& counters) {
    // Collect the address every active lane wants.
    std::set<std::uint32_t> blocks;
    std::set<std::uint32_t> distinct_words;
    std::uint32_t lanes_participating = 0;

    for (std::uint32_t lane = 0; lane < kWarpSize; ++lane) {
        if (!active_.test(lane)) {
            continue;
        }
        ++lanes_participating;

        const std::uint32_t addr = static_cast<std::uint32_t>(threads_[lane].regs[inst.rs1]) +
            static_cast<std::uint32_t>(inst.imm);

        // Integer division by the transaction size gives the block index.
        // Two addresses in the same block are served by one transaction, which
        // is the entire coalescing rule.
        blocks.insert(addr / kTransactionBytes);
        blocks.insert((addr + 3) / kTransactionBytes);
        distinct_words.insert(addr);
    }

    if (lanes_participating == 0) {
        return;
    }

    // The transaction count is the cost. Not the lane count, not the byte
    // count — the number of distinct blocks touched.
    const std::uint32_t transactions =
        static_cast<std::uint32_t>(blocks.size());

    counters.memory_instructions++;
    counters.memory_transactions += transactions;
    counters.memory_lanes += lanes_participating;

    // The ideal for this access: how few transactions could have served the
    // distinct words if packed. Recording it alongside the actual
    // count means the counter reports an efficiency, not a raw number that
    // requires knowing the kernel to interpret.
    const auto packed = (distinct_words.size() * 4 + kTransactionBytes - 1) /
                        kTransactionBytes;
    const auto ideal = std::min(packed, blocks.size());
    counters.memory_transactions_ideal += ideal;

    for (std::uint32_t lane = 0; lane < kWarpSize; ++lane) {
        if (!active_.test(lane)) {
            continue;
        }
        const std::uint32_t addr = static_cast<std::uint32_t>(threads_[lane].regs[inst.rs1]) +
            static_cast<std::uint32_t>(inst.imm);

        if (inst.op == Op::Load) {
            threads_[lane].regs[inst.rd] = mem.read_word(addr);
            threads_[lane].regs[0] = 0;
        } else {
            mem.write_word(addr, threads_[lane].regs[inst.rs2]);
        }
    }
}

}  // namespace gpusim
