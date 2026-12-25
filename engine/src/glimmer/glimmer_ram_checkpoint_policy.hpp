#pragma once
// Bounded, rollback-aware checkpoint retention for Glimmer's host KV cache.
// Keep one checkpoint per 4096-token band on the same prefix chain, not just
// the newest two. A saved ring is only valid for its original checkpoint.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace glimmer_ram_policy {
inline constexpr int kAnchorSpan = 4096;
inline constexpr std::size_t kMaxSlots = 8;
inline constexpr int kRefreshMin = 512;

inline bool same_band(int a, int b) noexcept {
    return a / kAnchorSpan == b / kAnchorSpan;
}
inline bool related(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
    const auto n = std::min(a.size(), b.size());
    return n > 0 && std::equal(a.begin(), a.begin() + n, b.begin());
}
template<class Checkpoints>
std::size_t replace_index(const Checkpoints& checkpoints, const std::vector<int32_t>& ids) {
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
        const auto& r = checkpoints[i];
        if (same_band(r.committed, static_cast<int>(ids.size())) && related(r.ids, ids))
            return i;
    }
    return checkpoints.size();
}
template<class Checkpoints>
std::size_t lru_index(const Checkpoints& checkpoints) {
    std::size_t i = 0;
    for (std::size_t j = 1; j < checkpoints.size(); ++j)
        if (checkpoints[j].stamp < checkpoints[i].stamp) i = j;
    return i;
}
} // namespace glimmer_ram_policy

