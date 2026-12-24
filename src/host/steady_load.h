// BBHOST_STEADY_LOAD=<groups> (experimental, off by default): a light compute
// load kept on the GPU beside the game's frames, for a card that is only just
// stable - undervolted or overclocked.
//
// Uncapped, bbhost hands the GPU ten or so small submissions a frame, hundreds
// of frames a second, with the GPU 75-95% busy: it runs dry, or waits at a
// full barrier (before the upscaler), and then takes a full load at once,
// thousands of times a second. Every such step in the current drawn pulls the
// voltage down for a moment, which is what an undervolt has least room for. On
// an RX 9070 XT at -150 mV every device loss read with the progress markers on
// was in the upscaling's step, right after such a barrier. With this on, a few
// waves of arithmetic stay on the GPU between them, so the step starts from a
// load and not from nothing. Whether that holds a card that otherwise loses
// the device is not known: it is here to be tried.
//
// The jobs go to a queue of their own in the compute-only family, at the
// lowest priority, each a few milliseconds long and two in flight, while the
// game shows frames; nothing waits for them.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace steady_load {

constexpr std::uint32_t kMaxGroups = 1024;  // of 64 invocations
constexpr double kTargetMs = 4.0;           // a job's length
constexpr std::uint32_t kFirstTurns = 256, kMinTurns = 16, kMaxTurns = 1u << 20;

// The groups a job runs (BBHOST_STEADY_LOAD), 0: off.
inline std::uint32_t groups_of(const char* e) {
    if (!e || !*e) return 0;
    char* end = nullptr;
    const long n = std::strtol(e, &end, 10);
    if (end == e || *end || n <= 0) return 0;
    return static_cast<std::uint32_t>(std::min<long>(n, kMaxGroups));
}

// BBHOST_STEADY_WHEN=upscale: a job a frame, only while its upscaling is on the
// GPU, where the losses were. The job waits for the submission before the
// upscaling's, reads a word until the upscaling begins, and ends with it.
constexpr std::uint32_t kUpscaleTurns = 1u << 16;  // its bound, about 7 ms of arithmetic
inline bool gated_of(const char* e) { return e && !std::strcmp(e, "upscale"); }

// The turns of the next job, from the last one's and how long it took: towards
// kTargetMs, at most twice or half of the last (a job is shared with frames
// of any length, so one reading says little).
inline std::uint32_t next_turns(std::uint32_t turns, double took_ms) {
    const double k = took_ms > 0.0 ? std::clamp(kTargetMs / took_ms, 0.5, 2.0) : 2.0;
    return static_cast<std::uint32_t>(std::clamp(turns * k, double{kMinTurns}, double{kMaxTurns}));
}

}  // namespace steady_load

namespace gpu {
// Whether the device is to have a queue for it (gpu.cpp, as the device is made).
bool steady_load_wanted();
// Why its queue cannot be made at the low global priority; null: it can.
const char* steady_load_low_missing(VkPhysicalDevice phys, std::uint32_t family);
// Once the device is made: its thread, jobs on queue `index` of `family`.
void steady_load_start(std::uint32_t family, std::uint32_t index);
// The upscaling begins or has ended in `cmd`, outside a pass (upscale_pass.cpp; BBHOST_STEADY_WHEN=upscale).
void steady_load_gate(VkCommandBuffer cmd, bool on);
}  // namespace gpu
