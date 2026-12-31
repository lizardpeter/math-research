#pragma once

// Study 78 supplies the atlas, input format, exact reference and range builder.
#define main continuous78main
#include "../continuous-shadows/study.cpp"
#undef main
#include <cstring>
#include <numeric>

const vector<string> keys81 = {"light", "cost", "tile128", "tile64", "tile32", "joint"};
#ifdef PROBE
const vector<string> methods81 = {"full", "cached", "tile128", "tile32", "auto"};
const vector<string> scenes81 = {"linear", "block64", "block512", "one64",     "one16",
                                 "one4",   "random",  "varied",   "fineDepth", "clutter"};
#else
const vector<string> methods81 = {"full",    "cached", "light",  "cost",
                                  "tile128", "tile64", "tile32", "joint"};
const vector<string> scenes81 = {"row", "packet",     "patch",          "shuffle",
                                 "mix", "mixShuffle", "contactShuffle", "repeat"};
#endif
constexpr U bins81 = 4096, ids81 = bins81 + Atlas::total;

vector<string> kernels81() {
    vector<string> all = {"reduce32", "reduce128", "full", "hybrid", "scan", "sorted"};
    for (auto key : keys81) {
        all.push_back("count" + key);
        all.push_back("write" + key);
    }
#ifdef PROBE
    for (auto name : {"probe", "countauto", "scanAuto", "writeauto", "sortedAuto"})
        all.push_back(name);
#endif
    return all;
}

struct Order : Atlas {
    Buf scratch{};
    explicit Order(bool stats)
        : Atlas(kernels81(), stats,
#ifdef PROBE
                true
#else
                false
#endif
          ) {
        U count = 0;
        ok(vkEnumeratePhysicalDevices(ins, &count, nullptr));
        vector<VkPhysicalDevice> list(count);
        ok(vkEnumeratePhysicalDevices(ins, &count, list.data()));
        VkPhysicalDeviceMemoryProperties mem{};
        for (auto gpu : list) {
            VkPhysicalDeviceProperties info;
            vkGetPhysicalDeviceProperties(gpu, &info);
            if (info.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
                break;
            }
        }
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.size = 4 * (ids81 + Atlas::total + 3);
        bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        ok(vkCreateBuffer(dev, &bc, nullptr, &scratch.id));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, scratch.id, &mr);
        U i = 0;
        while (i < mem.memoryTypeCount &&
               (!(mr.memoryTypeBits & (1u << i)) ||
                !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            i++;
        test(i < mem.memoryTypeCount, "GPU work buffer unavailable");
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = mr.size;
        alloc.memoryTypeIndex = i;
        ok(vkAllocateMemory(dev, &alloc, nullptr, &scratch.mem));
        ok(vkBindBufferMemory(dev, scratch.id, scratch.mem, 0));
        VkDescriptorBufferInfo bi{scratch.id, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = sets[0];
        w.dstBinding = 4;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.descriptorCount = 1;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
    ~Order() {
        vkDestroyBuffer(dev, scratch.id, nullptr);
        vkFreeMemory(dev, scratch.mem, nullptr);
    }
    void group(string m, U n) {
        vkCmdFillBuffer(cb, scratch.id, 0, 4 * bins81, 0);
        barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
#ifdef PROBE
        if (m == "auto") {
            vkCmdPushConstants(cb, full, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(n), &n);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at("probe"));
            vkCmdDispatch(cb, 1, 1, 1);
            sync();
        }
#endif
        runShader("count" + m, n);
        sync();
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                          pipelines.at(m == "auto" ? "scanAuto" : "scan"));
        vkCmdDispatch(cb, 1, 1, 1);
        sync();
        runShader("write" + m, n);
        sync();
    }
    double evaluate(string m, U n, bool clear) {
        start();
        if (clear) {
            vkCmdFillBuffer(cb, bufs[3].id, 0, VK_WHOLE_SIZE, 0xffffffff);
            barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        bindAll();
        beginTime();
        if (m == "full" || m == "cached")
            runShader(m == "cached" ? "hybrid" : "full", n);
        else {
            group(m, n);
            runShader(m == "auto" ? "sortedAuto" : "sorted", n);
        }
        endTime();
        readback(3, 4 * n);
        submit();
        return elapsed();
    }
    array<U, 3> decision() {
        start();
        barrier(CS, TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy{4ull * (ids81 + Atlas::total), 0, 12};
        vkCmdCopyBuffer(cb, scratch.id, bufs[4].id, 1, &copy);
        barrier(TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        submit();
        auto p = static_cast<const U *>(ptr);
        return {p[0], p[1], p[2]};
    }
    vector<U> ids(string m, U n) {
        start();
        bindAll();
        group(m, n);
        barrier(CS, TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy{4ull * ids81, 0, 4ull * n};
        vkCmdCopyBuffer(cb, scratch.id, bufs[4].id, 1, &copy);
        barrier(TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        submit();
        auto p = static_cast<const U *>(ptr);
        return {p, p + n};
    }
};
