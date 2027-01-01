#pragma once
#include <cstdint>
#include <string_view>

namespace gsv {
inline bool supportsAutoTensorRT(std::string_view name, uint64_t freeMiB, uint64_t reserveMiB) {
    // Consumer model numbers only. Exclude workstation names, 3050 and x050 parts.
    constexpr std::string_view prefix = "GeForce RTX ";
    const auto pos = name.find(prefix);
    if (pos == name.npos || freeMiB < reserveMiB || freeMiB - reserveMiB < 4608)
        return false;
    name.remove_prefix(pos + prefix.size());
    if (name.size() < 4 || (name.size() > 4 && name[4] >= '0' && name[4] <= '9'))
        return false;
    int model = 0;
    for (char c : name.substr(0, 4)) {
        if (c < '0' || c > '9')
            return false;
        model = model * 10 + (c - '0');
    }
    return model >= 3060 && model % 100 >= 60;
}
} // namespace gsv
