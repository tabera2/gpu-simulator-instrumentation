#include "counters.hpp"

#include <sstream>
#include <iomanip>

namespace gpusim {

// The report leads with the derived metrics and puts raw counts underneath.
//
// Ordering is a design decision, not formatting. The person reading this wants
// to know whether the kernel is healthy, and only then which raw number
// explains why. A report that opens with a wall of counts makes them do the
// division themselves, and most will not.
std::string Counters::report() const {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3);

    out << "=== kernel health ===\n";
    out << "  lane utilization       " << lane_utilization();
    if (lane_utilization() < 0.5) {
        out << "   <-- LOW: divergence or launch shape";
    }
    out << "\n";

    out << "  divergence rate        " << divergence_rate();
    if (divergence_rate() > 0.1) {
        out << "   <-- HIGH";
    }
    out << "\n";

    out << "  coalescing efficiency  " << coalescing_efficiency();
    if (coalescing_efficiency() < 0.5) {
        out << "   <-- POOR: check access stride";
    }
    out << "\n";

    out << "  memory intensity       " << memory_intensity() << "\n";

    out << "\n=== raw counts ===\n";
    out << "  instructions issued    " << instructions_issued << "\n";
    out << "  lanes active           " << lanes_active << "\n";
    out << "  branches (uni/div)     " << branches_uniform << " / "
        << branches_divergent << "\n";
    out << "  memory transactions    " << memory_transactions << " (ideal "
        << memory_transactions_ideal << ")\n";

    return out.str();
}

}  // namespace gpusim
