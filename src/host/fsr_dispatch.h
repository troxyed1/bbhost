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

// Writes the word of dispatch `seq` before it (gpu.cpp); null: none.
using Marker = void (*)(VkCommandBuffer cmd, std::uint32_t seq);

// What FSR is to be given for `next`: `next` itself with neither pieces nor a marker asked for.
PFN_vkGetDeviceProcAddr hook(VkDevice device, PFN_vkGetDeviceProcAddr next, std::uint32_t pieces, Marker marker);
std::uint32_t pieces_asked();  // BBHOST_FSR_PIECES, 0: off
// An evaluation begins: its dispatches are counted from 1.
void begin();
std::uint64_t in_pieces();  // the dispatches made in pieces so far
// Dispatch `seq` in words, for a device-loss report.
std::string describe(std::uint32_t seq);

}  // namespace fsr_dispatch
