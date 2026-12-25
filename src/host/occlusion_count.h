// The walk of a recording's occlusion items (occlusion.cpp), on the host: what
// shaders/occlusion.comp does on the GPU, for the items it meets where the host
// writes the counts into the game's blocks - queries, unmeasured draws and held
// dumps. Kept here without the renderer, so a test can run it.
//
// The running total T and the samples since the last dump carry over from one
// submission to the next: an object's begin can lie in one and its end in the
// next. So submissions are walked once each, in the order they went in.
#pragma once

#include <cstddef>
#include <cstdint>

namespace occlusion_count {

// An item, as the shader reads it (a uvec4).
struct Item {
    std::uint32_t x, y, z, w;
};
enum : std::uint32_t { kItemQuery = 0, kItemUnmeasured = 1, kItemDump = 2, kItemPredicate = 3, kItemDumpHeld = 4 };

inline constexpr std::uint64_t kUnmeasured = 0x2ffffff;  // what a draw not measured adds: plainly visible (the shader's kUnmeasured)

struct Totals {
    std::uint64_t total = 0;  // T, at the last dump
    std::uint64_t acc = 0;    // samples since
    bool bad = false;         // a query since the last dump was not available (it reads visible)
};
struct Seen {
    std::uint64_t written = 0, not_ready = 0, unavailable = 0;  // the report's
};

// `items` in order: `results` holds {samples, available} for each query by its
// number, `held` takes a held dump's T at its place. Not `precise`: a nonzero
// result counts as plainly visible. False at an item only the GPU can take.
inline bool walk(Totals& t, const Item* items, std::size_t n, const std::uint64_t* results, bool precise, std::uint64_t* held, Seen& seen) {
    for (std::size_t k = 0; k < n; ++k) {
        const Item& it = items[k];
        switch (it.x & 0xff) {
            case kItemQuery: {
                const std::uint64_t samples = results[2 * std::size_t{it.y}], available = results[2 * std::size_t{it.y} + 1];
                if (!available) {
                    t.bad = true;
                    ++seen.unavailable;
                    t.acc += kUnmeasured;
                } else {
                    t.acc += !precise && samples ? kUnmeasured : samples;
                }
                break;
            }
            case kItemUnmeasured: t.acc += kUnmeasured; break;
            case kItemDumpHeld:
                t.total += t.acc;
                t.acc = 0;
                seen.not_ready += t.bad;
                t.bad = false;
                held[it.y] = t.total;
                ++seen.written;
                break;
            default: return false;
        }
    }
    return true;
}

}  // namespace occlusion_count
