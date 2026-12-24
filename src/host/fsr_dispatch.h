// The dispatches of AMD's FSR on their way to the GPU. FSR gets its Vulkan
// functions from the host (its API's vkGetDeviceProcAddr), so the host can
// stand between: the calls are Vulkan's own, and nothing of AMD's is changed.
//
// BBHOST_FSR_PIECES=<groups> (experimental, off by default): a dispatch of
// more workgroups than that is made in pieces of whole rows, each piece
// waiting for the one before. The same groups run with the same numbers
// (vkCmdDispatchBase), but fewer of them at a time: at FSR 4's step - dense
// arithmetic over the whole GPU at once - the card draws the most current,
// and its voltage sags the most. Every loss read with the progress markers on
// an undervolted RX 9070 XT was inside that step. Whether it holds such a card
// is not known; it costs some frame rate, more the smaller the pieces.
//
// BBHOST_FSR_DAMP=<groups>[:<turns>][@<dispatch>[,<dispatch>...]] (experimental, off by default): a light
// piece of arithmetic (host/shaders/steady_load.comp) is dispatched just ahead
// of each of FSR's dispatches of kDampFrom groups or more (or of those of
// these numbers in each evaluation; ';<groups>[:<turns>]' after that gives
// the other large ones a lighter piece), with nothing
// between the two: its waves hold a few of each unit's slots while FSR's run,
// so that FSR's densest arithmetic fills less of the card at once. Two losses
// read with a marker on each dispatch, at -150 mV, were both in the same one,
// FSR 4's twentieth of 28 (15 x 135 groups at 1080p). It goes into the same
// command buffer: no queue, no submission and no thread of its own.
//
// With the progress markers on (BBHOST_GPU_CHECKPOINTS=markers) each of FSR's
// dispatches has a word before it, so a device-loss report names the one the
// GPU stopped in.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace fsr_dispatch {

// The rows of groups a piece takes, for a dispatch of x by y by z groups; y (or more): the dispatch as it is.
constexpr std::uint32_t kMaxPieces = 64;  // of one layer: smaller pieces than this allows are made larger
constexpr std::uint32_t piece_rows(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t groups) {
    if (!groups || !x || !y || !z || std::uint64_t{x} * y * z <= groups) return y;
    return std::max({1u, groups / x, (y + kMaxPieces - 1) / kMaxPieces});
}

constexpr std::uint32_t kDampFrom = 1000;
constexpr std::uint32_t kRestFrom = 2000;  // (a smaller one is over before the light one is)
struct Damp {
    std::uint64_t only = 0;  // these dispatches of an evaluation (bit n - 1: number n, up to 64), 0: by their size
    std::uint32_t from = kDampFrom;         // ahead of dispatches of this many groups (the tests: fewer)
    std::uint32_t rest_groups = 0, rest_turns = 100;  // ahead of the others of kRestFrom groups or more (after a ';')
    std::uint32_t groups = 0, turns = 200;  // (200 turns of 256 groups: a guess of some 30 us alone on an RX 9070 XT)
};
Damp damp_of(const char* e);
Damp damp_asked();  // BBHOST_FSR_DAMP

// Writes the word of dispatch `seq` before it (gpu.cpp); null: none.
using Marker = void (*)(VkCommandBuffer cmd, std::uint32_t seq);

// What FSR is to be given for `next`: `next` itself with nothing asked for.
PFN_vkGetDeviceProcAddr hook(VkDevice device, PFN_vkGetDeviceProcAddr next, std::uint32_t pieces, Marker marker,
                             Damp damp = {});
std::uint32_t pieces_asked();  // BBHOST_FSR_PIECES, 0: off
// An evaluation begins: its dispatches are counted from 1.
void begin();
std::uint64_t in_pieces();  // the dispatches made in pieces so far
std::uint64_t damped();     // and the ones with the light one ahead
// Dispatch `seq` in words, for a device-loss report.
std::string describe(std::uint32_t seq);

}  // namespace fsr_dispatch
