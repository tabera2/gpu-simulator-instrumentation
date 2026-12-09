#include "counters.hpp"
#include "memory.hpp"
#include "timing.hpp"
#include "warp.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using gpusim::Instruction;
using gpusim::Op;

struct Operation {
    Op code;
    const char* operands;
};

// d/s/t are register fields, p is a predicate, i an immediate, b a branch
// target, and j an optional join target.
const std::unordered_map<std::string, Operation> operations{
    {"nop", {Op::Nop, ""}},       {"add", {Op::Add, "dst"}},
    {"mul", {Op::Mul, "dst"}},    {"fma", {Op::Fma, "dst"}},
    {"load", {Op::Load, "dsi"}},  {"store", {Op::Store, "sit"}},
    {"setlt", {Op::SetLt, "pst"}},{"branch", {Op::Branch, "pbj"}},
    {"jump", {Op::Jump, "b"}},    {"tidx", {Op::TidX, "d"}},
    {"exit", {Op::Exit, ""}},     {"li", {Op::Li, "di"}},
    {"and", {Op::And, "dst"}},
};

std::int32_t number(const std::string& token) {
    std::size_t end = 0;
    const auto value = std::stoll(token, &end, 10);
    if (end != token.size() || value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max()) {
        throw std::runtime_error("invalid integer: " + token);
    }
    return static_cast<std::int32_t>(value);
}

std::uint8_t reg(const std::string& token, char prefix, std::int32_t count) {
    if (token.size() < 2 || token.front() != prefix) {
        throw std::runtime_error("invalid register: " + token);
    }
    const auto index = number(token.substr(1));
    if (index < 0 || index >= count) {
        throw std::runtime_error("register out of range: " + token);
    }
    return static_cast<std::uint8_t>(index);
}

struct SourceLine {
    std::size_t number;
    std::string text;
};

std::vector<Instruction> assemble(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open kernel: " + path);
    }

    std::vector<SourceLine> lines;
    std::unordered_map<std::string, std::int32_t> labels;
    std::size_t line_number = 0;
    for (std::string line; std::getline(input, line);) {
        ++line_number;
        line = line.substr(0, line.find('#'));
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream stream(line);
        std::string first;
        if (!(stream >> first)) {
            continue;
        }
        if (first.back() == ':') {
            first.pop_back();
            if (first.empty() || !labels.emplace(first, lines.size()).second) {
                throw std::runtime_error(path + ":" + std::to_string(line_number) +
                                         ": invalid or duplicate label");
            }
            if (!std::getline(stream, line) ||
                line.find_first_not_of(" \t\r") == std::string::npos) {
                continue;
            }
        }
        lines.push_back({line_number, line});
    }
    if (lines.empty()) {
        throw std::runtime_error("empty kernel: " + path);
    }

    const auto target = [&](const std::string& token) {
        const auto label = labels.find(token);
        const auto pc = label == labels.end() ? number(token) : label->second;
        if (pc < 0 || static_cast<std::size_t>(pc) >= lines.size()) {
            throw std::runtime_error("target out of range: " + token);
        }
        return pc;
    };

    std::vector<Instruction> program;
    for (const auto& line : lines) {
        try {
            std::istringstream stream(line.text);
            std::string mnemonic;
            stream >> mnemonic;
            const auto operation = operations.find(mnemonic);
            if (operation == operations.end()) {
                throw std::runtime_error("unknown instruction: " + mnemonic);
            }
            Instruction instruction{operation->second.code, 0, 0, 0, 0, 0};
            for (const char field : std::string(operation->second.operands)) {
                std::string token;
                if (!(stream >> token)) {
                    if (field == 'j') {
                        break;
                    }
                    throw std::runtime_error("missing operand");
                }
                switch (field) {
                    case 'd': instruction.rd = reg(token, 'r', 16); break;
                    case 's': instruction.rs1 = reg(token, 'r', 16); break;
                    case 't': instruction.rs2 = reg(token, 'r', 16); break;
                    case 'p': instruction.pd = reg(token, 'p', 4); break;
                    case 'i': instruction.imm = number(token); break;
                    case 'b': instruction.imm = target(token); break;
                    case 'j': instruction.join = target(token); break;
                }
            }
            std::string extra;
            if (stream >> extra) {
                throw std::runtime_error("unexpected operand: " + extra);
            }
            program.push_back(instruction);
        } catch (const std::exception& error) {
            throw std::runtime_error(path + ":" + std::to_string(line.number) +
                                     ": " + error.what());
        }
    }
    return program;
}

void print_json(const gpusim::Counters& c, std::uint64_t cycles) {
    std::cout << std::setprecision(17)
              << "{\"instructions_issued\":" << c.instructions_issued
              << ",\"lanes_active\":" << c.lanes_active
              << ",\"lane_slots\":" << c.lane_slots
              << ",\"branches_uniform\":" << c.branches_uniform
              << ",\"branches_divergent\":" << c.branches_divergent
              << ",\"divergent_lane_cycles\":" << c.divergent_lane_cycles
              << ",\"memory_instructions\":" << c.memory_instructions
              << ",\"memory_lanes\":" << c.memory_lanes
              << ",\"memory_transactions\":" << c.memory_transactions
              << ",\"memory_transactions_ideal\":" << c.memory_transactions_ideal
              << ",\"lane_utilization\":" << c.lane_utilization()
              << ",\"divergence_rate\":" << c.divergence_rate()
              << ",\"coalescing_efficiency\":" << c.coalescing_efficiency()
              << ",\"memory_intensity\":" << c.memory_intensity()
              << ",\"estimated_cycles\":" << cycles << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: gpusim KERNEL [--threads N] [--counters] [--json]\n";
        return argc < 2 ? 1 : 0;
    }
    try {
        std::uint32_t threads = gpusim::kWarpSize;
        bool json = false;
        for (int i = 2; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--threads" && i + 1 < argc) {
                const auto requested = number(argv[++i]);
                if (requested <= 0) {
                    throw std::runtime_error("thread count must be positive");
                }
                threads = static_cast<std::uint32_t>(requested);
            } else if (option == "--json") {
                json = true;
            } else if (option != "--counters") {
                throw std::runtime_error("invalid option: " + option);
            }
        }

        const auto program = assemble(argv[1]);
        gpusim::Counters counters;
        gpusim::Memory memory;
        for (std::uint32_t base = 0; base < threads; base += gpusim::kWarpSize) {
            gpusim::Warp warp(base / gpusim::kWarpSize, base, threads);
            while (warp.step(program, memory, counters)) {}
        }

        const auto cycles = gpusim::TimingModel({}).estimate_cycles(counters);
        if (json) {
            print_json(counters, cycles);
        } else {
            std::cout << counters.report() << "  estimated cycles       " << cycles << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "gpusim: " << error.what() << '\n';
        return 1;
    }
}
