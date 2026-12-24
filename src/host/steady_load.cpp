// The steady load (host/steady_load.h): its pipeline, its jobs and the thread
// that keeps two of them on their queue while the game shows frames.
#include "host/steady_load.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "core/host_clock.h"
#include "core/portable.h"
#include "hle/modules.h"
#include "host/gpu_internal.h"
#include "host/shaders/steady_load.spv.h"
#include "log.h"

namespace gpu {
namespace {

constexpr int kJobs = 2;  // in flight

struct Load {
    std::uint32_t groups = 0;
    bool gated = false, made = false;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd[kJobs] = {};
    VkSemaphore timeline = VK_NULL_HANDLE;  // a job's number once it has run
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    DevBuffer sink;
};
Load g_load;

bool make(std::uint32_t family, std::uint32_t index) {
    Load& l = g_load;
    vkGetDeviceQueue(g.device, family, index, &l.queue);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    if (!l.queue || vkCreateCommandPool(g.device, &pci, nullptr, &l.pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = l.pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kJobs;
    if (vkAllocateCommandBuffers(g.device, &cai, l.cmd) != VK_SUCCESS) return false;
    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &st;
    if (vkCreateSemaphore(g.device, &sci, nullptr, &l.timeline) != VK_SUCCESS) return false;
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(g.device, &pli, nullptr, &l.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = sizeof(k_steady_load_spv);
    smi.pCode = k_steady_load_spv;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(g.device, &smi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = l.layout;
    const bool ok = vkCreateComputePipelines(g.device, VK_NULL_HANDLE, 1, &ci, nullptr, &l.pipeline) == VK_SUCCESS;
    vkDestroyShaderModule(g.device, module, nullptr);
    return ok && create_dev_buffer(l.sink, 64, false);  // (the video memory: a gated wave reads it all the time)
}

// Job `n` recorded and handed to its queue. Under the queue lock, as every
// submission is: whoever waits for the whole device holds it.
bool submit(std::uint64_t n, std::uint32_t turns) {
    Load& l = g_load;
    const VkCommandBuffer cmd = l.cmd[n % kJobs];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;
    struct Push {
        std::uint64_t sink;
        std::uint32_t turns, gated;
    } push{l.sink.address, turns, l.gated ? 1u : 0u};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, l.pipeline);
    vkCmdPushConstants(cmd, l.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, l.groups, 1, 1);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = &n;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.pNext = &ti;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &l.timeline;
    std::lock_guard<std::mutex> q(g.queue_mu);
    return vkQueueSubmit(l.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS;
}

// Until job `n` has run; false when it has not within two seconds.
bool wait(std::uint64_t n) {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g_load.timeline;
    wi.pValues = &n;
    return vkWaitSemaphores(g.device, &wi, 2000000000ull) == VK_SUCCESS;
}

void run() {
    host_thread_set_name("bb-steady-load");
    using Clock = std::chrono::steady_clock;
    std::uint64_t n = 0, flip = 0, jobs = 0;
    std::uint32_t turns = steady_load::kFirstTurns;
    double ms = 0.0;
    Clock::time_point flipped = Clock::now(), done{}, said = Clock::now();
    bool running = false;
    for (;;) {
        // Only while frames are shown: nothing at the setup window, or once the game has stopped.
        const Clock::time_point now = Clock::now();
        if (const std::uint64_t f = hle_video_flip_count(); f != flip) {
            flip = f;
            flipped = now;
        }
        if (now - flipped > std::chrono::milliseconds(250)) {
            running = false;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        if (!submit(n + 1, turns)) break;
        ++n;
        if (n < kJobs) continue;
        if (!wait(n - 1)) break;
        // Two in flight: from one's end to the next one's is the next one's length.
        const Clock::time_point end = Clock::now();
        if (running) {
            const double took = std::chrono::duration<double, std::milli>(end - done).count();
            turns = steady_load::next_turns(turns, took);
            ms += took;
            ++jobs;
        }
        running = true;
        done = end;
        if (end - said > std::chrono::seconds(30) && jobs) {
            host_log("gpu: steady load: %llu jobs of %.1f ms on average, %u groups, %u turns now", static_cast<unsigned long long>(jobs),
                     ms / static_cast<double>(jobs), g_load.groups, turns);
            said = end;
            jobs = 0;
            ms = 0.0;
        }
    }
    host_log("gpu: steady load: ended after %llu jobs (the device is lost, or a job did not finish)", static_cast<unsigned long long>(n));
}

}  // namespace

bool steady_load_wanted() {
    static const std::uint32_t groups = steady_load::groups_of(std::getenv("BBHOST_STEADY_LOAD"));
    g_load.groups = groups;
    g_load.gated = steady_load::gated_of(std::getenv("BBHOST_STEADY_WHEN"));
    return groups != 0;
}

const char* steady_load_low_missing(VkPhysicalDevice phys, std::uint32_t family) {
    std::uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, ext.data());
    if (std::none_of(ext.begin(), ext.end(), [](const auto& e) { return !std::strcmp(e.extensionName, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME); }))
        return "the driver has no VK_KHR_global_priority";
    vkGetPhysicalDeviceQueueFamilyProperties2(phys, &n, nullptr);
    std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> prios(n, {VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR});
    std::vector<VkQueueFamilyProperties2> fams(n, {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
    for (std::uint32_t i = 0; i < n; ++i) fams[i].pNext = &prios[i];
    vkGetPhysicalDeviceQueueFamilyProperties2(phys, &n, fams.data());
    if (family < n)
        for (std::uint32_t i = 0; i < std::min<std::uint32_t>(prios[family].priorityCount, VK_MAX_GLOBAL_PRIORITY_SIZE_KHR); ++i)
            if (prios[family].priorities[i] == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR) return nullptr;
    return "the compute family has no low global priority";
}

void steady_load_start(std::uint32_t family, std::uint32_t index) {
    if (!make(family, index)) {
        host_log("gpu: steady load: its queue, pipeline or buffer could not be made; off");
        return;
    }
    host_log("gpu: steady load on (BBHOST_STEADY_LOAD=%u, experimental): %u invocations of arithmetic kept on queue %u of compute family %u "
             "%s, at the lowest priority",
             g_load.groups, g_load.groups * 64, index, family,
             g_load.gated ? "while a frame's upscaling runs (BBHOST_STEADY_WHEN=upscale)" : "beside the frames");
    g_load.made = true;
    std::thread(run).detach();
}

// Written as the front end comes to it: at the start before the work ahead of
// the upscaling has drained. The waves see it soon after, not at once, and
// nothing depends on when.
void steady_load_gate(VkCommandBuffer cmd, bool on) {
    if (!g_load.made || !g_load.gated) return;
    const std::uint32_t word = on ? 1 : 0;
    vkCmdUpdateBuffer(cmd, g_load.sink.buffer, 4, 4, &word);
}

}  // namespace gpu
