#include "host/fsr_dispatch.h"

#include "log.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace fsr_dispatch {
namespace {

PFN_vkGetDeviceProcAddr g_next = nullptr;
PFN_vkCreateComputePipelines g_create = nullptr;
PFN_vkCmdDispatch g_dispatch = nullptr;
PFN_vkCmdDispatchIndirect g_indirect = nullptr;
PFN_vkCmdDispatchBase g_base = nullptr;
PFN_vkCmdPipelineBarrier g_barrier = nullptr;
std::uint32_t g_pieces = 0;
Marker g_marker = nullptr;
// A pipeline was made whose flags could not be given the base's: no dispatch is made in pieces from then on.
std::atomic<bool> g_whole{false};
std::atomic<std::uint64_t> g_split{0};

// The last dispatches (or pieces) by number. Written where they are recorded,
// one thread at a time (the renderer's lock); read after the device is lost.
struct Note {
    std::uint32_t seq = 0, evaluation = 0, number = 0, x = 0, y = 0, z = 0, row = 0, rows = 0;
};
constexpr std::uint32_t kNotes = 4096;
Note g_notes[kNotes];
std::uint32_t g_seq = 0, g_evaluation = 0, g_number = 0;
std::uint32_t g_told = 0;  // evaluations whose dispatches are logged

void mark(VkCommandBuffer cmd, std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t row, std::uint32_t rows) {
    if (!g_marker) return;
    if (++g_seq == 0) g_seq = 1;  // 0: the word before any
    g_notes[g_seq % kNotes] = {g_seq, g_evaluation, g_number, x, y, z, row, rows};
    g_marker(cmd, g_seq);
}

VKAPI_ATTR VkResult VKAPI_CALL create_pipelines(VkDevice device, VkPipelineCache cache, std::uint32_t n, const VkComputePipelineCreateInfo* infos,
                                                const VkAllocationCallbacks* alloc, VkPipeline* out) {
    std::vector<VkComputePipelineCreateInfo> own(infos, infos + n);
    for (VkComputePipelineCreateInfo& i : own) {
        // (VK_KHR_maintenance5's flags in the chain take the place of these.)
        for (auto* s = static_cast<const VkBaseInStructure*>(i.pNext); s; s = s->pNext)
            if (s->sType == static_cast<VkStructureType>(1000470005)) g_whole.store(true, std::memory_order_relaxed);
        i.flags |= VK_PIPELINE_CREATE_DISPATCH_BASE;
    }
    return g_create(device, cache, n, own.data(), alloc, out);
}

VKAPI_ATTR void VKAPI_CALL cmd_dispatch(VkCommandBuffer cmd, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    ++g_number;
    const std::uint32_t rows = g_whole.load(std::memory_order_relaxed) ? y : piece_rows(x, y, z, g_pieces);
    if (g_evaluation && g_told < 2 && g_number <= 64)
        host_log("fsr: evaluation %u, dispatch %u: %u x %u x %u groups%s", g_evaluation, g_number, x, y, z,
                 rows < y ? (", in " + std::to_string(std::uint64_t{(y + rows - 1) / rows} * z) + " pieces").c_str() : "");
    if (rows >= y) {
        mark(cmd, x, y, z, 0, y);
        g_dispatch(cmd, x, y, z);
        return;
    }
    // Nothing is written by one group of a dispatch for another without its own
    // synchronisation, so the pieces only wait for one another: no caches.
    g_split.fetch_add(1, std::memory_order_relaxed);
    bool first = true;
    for (std::uint32_t layer = 0; layer < z; ++layer) {
        for (std::uint32_t row = 0; row < y; row += rows) {
            if (!first)
                g_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
            first = false;
            const std::uint32_t count = std::min(rows, y - row);
            mark(cmd, x, y, z, row, count);
            g_base(cmd, 0, row, layer, x, count, 1);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL cmd_dispatch_indirect(VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset) {
    ++g_number;
    if (g_evaluation && g_told < 2 && g_number <= 64)
        host_log("fsr: evaluation %u, dispatch %u: its groups from a buffer", g_evaluation, g_number);
    mark(cmd, 0, 0, 0, 0, 0);
    g_indirect(cmd, buffer, offset);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL get_device_proc_addr(VkDevice device, const char* name) {
    PFN_vkVoidFunction real = g_next(device, name);
    if (!real || !name) return real;
    if (!std::strcmp(name, "vkGetDeviceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(&get_device_proc_addr);
    if (!std::strcmp(name, "vkCmdDispatch")) return reinterpret_cast<PFN_vkVoidFunction>(&cmd_dispatch);
    if (!std::strcmp(name, "vkCmdDispatchIndirect")) return reinterpret_cast<PFN_vkVoidFunction>(&cmd_dispatch_indirect);
    if (g_pieces && !std::strcmp(name, "vkCreateComputePipelines")) return reinterpret_cast<PFN_vkVoidFunction>(&create_pipelines);
    return real;
}

}  // namespace

std::uint32_t pieces_asked() {
    static const std::uint32_t groups = [] {
        const char* e = std::getenv("BBHOST_FSR_PIECES");
        const long n = e ? std::strtol(e, nullptr, 10) : 0;
        return n > 0 ? static_cast<std::uint32_t>(std::min(n, 1l << 20)) : 0u;
    }();
    return groups;
}

PFN_vkGetDeviceProcAddr hook(VkDevice device, PFN_vkGetDeviceProcAddr next, std::uint32_t pieces, Marker marker) {
    if (!pieces && !marker) return next;
    g_next = next;
    g_create = reinterpret_cast<PFN_vkCreateComputePipelines>(next(device, "vkCreateComputePipelines"));
    g_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(next(device, "vkCmdDispatch"));
    g_indirect = reinterpret_cast<PFN_vkCmdDispatchIndirect>(next(device, "vkCmdDispatchIndirect"));
    g_base = reinterpret_cast<PFN_vkCmdDispatchBase>(next(device, "vkCmdDispatchBase"));
    g_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(next(device, "vkCmdPipelineBarrier"));
    if (!g_create || !g_dispatch || !g_indirect || !g_barrier) return next;
    g_pieces = g_base ? pieces : 0;
    g_marker = marker;
    if (g_pieces)
        host_log("fsr: dispatches of more than %u groups are made in pieces, one after another (BBHOST_FSR_PIECES, experimental)", g_pieces);
    else if (pieces)
        host_log("fsr: BBHOST_FSR_PIECES needs vkCmdDispatchBase, which this device does not have");
    return &get_device_proc_addr;
}

std::uint64_t in_pieces() { return g_split.load(std::memory_order_relaxed); }

void begin() {
    if (g_number && g_told < 2) ++g_told;
    ++g_evaluation;
    g_number = 0;
}

std::string describe(std::uint32_t seq) {
    const Note& n = g_notes[seq % kNotes];
    if (!seq) return "(none)";
    if (n.seq != seq) return "dispatch word " + std::to_string(seq) + " (no longer noted)";
    std::string s = "dispatch " + std::to_string(n.number) + " of FSR's evaluation " + std::to_string(n.evaluation);
    if (!n.x) return s + " (its groups from a buffer)";
    s += " (" + std::to_string(n.x) + " x " + std::to_string(n.y) + " x " + std::to_string(n.z) + " groups";
    if (n.rows < n.y) s += ", rows " + std::to_string(n.row) + " to " + std::to_string(n.row + n.rows - 1);
    return s + ")";
}

}  // namespace fsr_dispatch
