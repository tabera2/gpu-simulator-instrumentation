#pragma once

#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace gpusim {

// Sparse byte-addressed memory. Uninitialized bytes read as zero.
class Memory {
public:
    std::int32_t read_word(std::uint32_t address) const {
        std::uint32_t bits = 0;
        for (unsigned byte = 0; byte < 4; ++byte) {
            const auto it = bytes_.find(address + byte);
            if (it != bytes_.end()) {
                bits |= static_cast<std::uint32_t>(it->second) << (8 * byte);
            }
        }
        std::int32_t value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    void write_word(std::uint32_t address, std::int32_t value) {
        const auto bits = static_cast<std::uint32_t>(value);
        for (unsigned byte = 0; byte < 4; ++byte) {
            bytes_[address + byte] = static_cast<std::uint8_t>(bits >> (8 * byte));
        }
    }

private:
    std::unordered_map<std::uint32_t, std::uint8_t> bytes_;
};

}  // namespace gpusim
