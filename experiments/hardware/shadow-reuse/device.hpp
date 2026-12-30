#pragma once
#include "../shadow-packets/packets.hpp"
#include "../shadow-packets/stats.hpp"
// Fixed-size batches. The dispatch base selects disjoint receiver and result
// ranges while all batches address the same depth and summary planes.
struct Device {
    VkInstance ins;
    VkPhysicalDeviceProperties prop{};
    VkQueue queue;
    VkDescriptorSetLayout sl;
    VkDescriptorPool pool;
    vector<VkDescriptorSet> sets;
    VkPipelineLayout layout;
    map<string, VkPipeline> pipelines;
    VkQueryPool timer;
    VkCommandPool commands;
    VkCommandBuffer cb;
    VkDevice dev;
    Buf bufs[6]{};
    // Per-buffer VkDeviceMemory allocations. All live until ~Device().
    struct Reservation {
        VkDeviceSize requested, allocated;
        U type, heap, flags;
    };
    vector<Reservation> reservations;
    void *ptr = nullptr;
    uint64_t mask;
    static constexpr VkDeviceSize bytes = N * sizeof(int);
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    Device(U batches, const vector<string> &entries, U views = 1, bool diagnostics = false,
           vector<VkDeviceSize> offsets = {}, bool indirect = false, vector<VkDeviceSize> sizes = {}) {
        test(views > 0 && views <= 16, "Invalid view count");
        if (offsets.empty())
            for (U i = 0; i < views; i++)
                offsets.push_back(i * bytes * 64);
        test(offsets.size() == views, "Invalid view offsets");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;

        ok(vkCreateInstance(&ici, nullptr, &ins));
        U num = 0;
        ok(vkEnumeratePhysicalDevices(ins, &num, nullptr));
        vector<VkPhysicalDevice> gpus(num);
        ok(vkEnumeratePhysicalDevices(ins, &num, gpus.data()));
        VkPhysicalDevice gpu{};

        for (auto g : gpus) {
            vkGetPhysicalDeviceProperties(g, &prop);
            if (prop.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                gpu = g;
                break;
            }
        }
        test(gpu && prop.apiVersion >= VK_API_VERSION_1_2, "No discrete Vulkan 1.2 device");
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &num, nullptr);
        vector<VkQueueFamilyProperties> qs(num);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &num, qs.data());
        U family = 0;
        while (family < num &&
               (!(qs[family].queueFlags & VK_QUEUE_COMPUTE_BIT) || !qs[family].timestampValidBits))
            family++;
        test(family < num, "No timestamp queue");
        mask = UINT64_MAX >> (64 - qs[family].timestampValidBits);
        cerr << prop.deviceName << " timestamp period " << prop.limits.timestampPeriod << " ns\n";
        float priority = .5f;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex = family;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;

        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        bool capture = diagnostics && enableStats(gpu, di, feature);
        if (diagnostics && !capture)
            cerr << "No pipeline statistics available\n";
        ok(vkCreateDevice(gpu, &di, nullptr, &dev));

        vkGetDeviceQueue(dev, family, 0, &queue);
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
        auto createBuffer = [&](VkDeviceSize size, bool host, bool allowIndirect = false) {
            Buf b{};
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size = size;
            bc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            if (allowIndirect)
                bc.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            ok(vkCreateBuffer(dev, &bc, nullptr, &b.id));
            VkMemoryRequirements mr;
            vkGetBufferMemoryRequirements(dev, b.id, &mr);
            U flags = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                           : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            U i = 0;
            while (i < mp.memoryTypeCount && (!(mr.memoryTypeBits & (1u << i)) ||
                                              ((mp.memoryTypes[i].propertyFlags & flags) != flags)))
                i++;
            test(i < mp.memoryTypeCount, "Missing memory type");
            if (host) {
                U cached = flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                for (U j = i; j < mp.memoryTypeCount; j++)
                    if ((mr.memoryTypeBits & (1u << j)) &&
                        (mp.memoryTypes[j].propertyFlags & cached) == cached) {
                        i = j;
                        break;
                    }
            }
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = i;
            ok(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
            ok(vkBindBufferMemory(dev, b.id, b.mem, 0));
            reservations.push_back({size, ai.allocationSize, i, mp.memoryTypes[i].heapIndex,
                                    mp.memoryTypes[i].propertyFlags});
            return b;
        };

        for (auto off : offsets)
            test(off % prop.limits.minStorageBufferOffsetAlignment == 0,
                 "Unsupported storage descriptor alignment");
        VkDeviceSize end = *max_element(offsets.begin(), offsets.end()) + bytes * 64;
        if (sizes.empty())
            sizes = {bytes * 64, bytes * 3 * batches, bytes * 4, bytes * batches,
                     bytes * (128 + 3 * batches), end};
        test(sizes.size() == 6 && (views == 1 || sizes[5] >= end), "buffer layout");
        for (U j = 0; j < 6; j++) {
            test(sizes[j] > 0, "empty buffer");
            bufs[j] = createBuffer(sizes[j], j == 4, j == 3 && indirect);
        }
        ok(vkMapMemory(dev, bufs[4].mem, 0, VK_WHOLE_SIZE, 0, &ptr));
        VkDescriptorSetLayoutBinding binds[5]{};
        for (U j = 0; j < 5; j++)
            binds[j] = {j, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 5;
        li.pBindings = binds;

        ok(vkCreateDescriptorSetLayout(dev, &li, nullptr, &sl));
        VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * views};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = views;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &psz;

        ok(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
        VkDescriptorSetAllocateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        si.descriptorPool = pool;
        si.descriptorSetCount = 1;
        si.pSetLayouts = &sl;

        // Extra views allow comparison of several prepacked layouts in random order.
        sets.resize(views);
        for (U v = 0; v < views; ++v) {
            ok(vkAllocateDescriptorSets(dev, &si, &sets[v]));
            for (U j = 0; j < 5; j++) {
                VkDescriptorBufferInfo bi{bufs[j == 4 ? 5 : j].id, 0, VK_WHOLE_SIZE};
                if (j == 4) {
                    bi.offset = offsets[v];
                    test(sizes[5] > offsets[v], "descriptor starts outside the buffer");
                    bi.range = min(bytes * 64, sizes[5] - offsets[v]);
                }
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = sets[v];
                w.dstBinding = j;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                w.pBufferInfo = &bi;
                vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
            }
        }
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Config)};
        VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        lc.setLayoutCount = 1;
        lc.pSetLayouts = &sl;
        lc.pushConstantRangeCount = 1;
        lc.pPushConstantRanges = &range;

        ok(vkCreatePipelineLayout(dev, &lc, nullptr, &layout));

        for (const auto &file : entries) {
            ifstream in(string(file) + ".spv", ios::binary | ios::ate);
            test(in.good(), "Missing shader");
            size_t len = size_t(in.tellg());
            vector<U> code(len / 4);
            test(len % 4 == 0 && len > 0, "SPIR-V size");
            in.seekg(0);
            in.read((char *)code.data(), len);
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = len;
            mi.pCode = code.data();
            VkShaderModule module;
            ok(vkCreateShaderModule(dev, &mi, nullptr, &module));
            VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pc.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
            if (capture)
                pc.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
            pc.layout = layout;
            pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pc.stage.module = module;
            pc.stage.pName = "main";
            VkPipeline pipeline;
            ok(vkCreateComputePipelines(dev, {}, 1, &pc, nullptr, &pipeline));

            if (capture)
                inspect(dev, pipeline, file.c_str());
            pipelines.emplace(file, pipeline);
            vkDestroyShaderModule(dev, module, nullptr);
        }
        VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qc.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qc.queryCount = 2;

        ok(vkCreateQueryPool(dev, &qc, nullptr, &timer));
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.queueFamilyIndex = family;
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        ok(vkCreateCommandPool(dev, &ci, nullptr, &commands));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = commands;
        ca.commandBufferCount = 1;

        ok(vkAllocateCommandBuffers(dev, &ca, &cb));
    }
    void start() {
        ok(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        ok(vkBeginCommandBuffer(cb, &b));
    }
    void submit() {
        ok(vkEndCommandBuffer(cb));
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cb;
        ok(vkQueueSubmit(queue, 1, &info, {}));
        ok(vkQueueWaitIdle(queue));
    }
    void barrier(U src, U dst, U before, U after) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = before;
        mb.dstAccessMask = after;
        vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    static constexpr U CS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, TR = VK_PIPELINE_STAGE_TRANSFER_BIT;

    void bind(U v = 0, U tiles = N) {
        Config cfg{tiles - 1};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets.at(v), 0,
                                nullptr);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
    }
    void dispatch(const string &kernel, U batch = 0) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at(kernel));
        vkCmdDispatchBase(cb, batch * (N / 128), 0, 0, N / 128, 1, 1);
    }
    void sync() {
        barrier(CS, CS, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    void beginTime() {
        vkCmdResetQueryPool(cb, timer, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timer, 0);
    }
    void endTime() {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timer, 1);
    }
    double elapsed() {
        uint64_t ticks[2];
        ok(vkGetQueryPoolResults(dev, timer, 0, 2, sizeof(ticks), ticks, 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double((ticks[1] - ticks[0]) & mask) * prop.limits.timestampPeriod / 1e3;
    }
    void upload(U index, U destWords, const void *values, U words, U dstOffset = 0) {
        memcpy(static_cast<int *>(ptr) + destWords, values, words * 4);
        VkBufferCopy region{destWords * 4ull, dstOffset * 4ull, 4ull * words};
        vkCmdCopyBuffer(cb, bufs[4].id, bufs[index].id, 1, &region);
    }
    void readback(U index, VkDeviceSize length) {
        barrier(CS, TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy{0, 0, length};
        vkCmdCopyBuffer(cb, bufs[index].id, bufs[4].id, 1, &copy);
        barrier(TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    }
    ~Device() {
        vkUnmapMemory(dev, bufs[4].mem);
        vkDestroyCommandPool(dev, commands, nullptr);
        vkDestroyQueryPool(dev, timer, nullptr);
        for (auto &[name, p] : pipelines)
            vkDestroyPipeline(dev, p, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyDescriptorPool(dev, pool, nullptr);
        vkDestroyDescriptorSetLayout(dev, sl, nullptr);
        for (auto b : bufs) {
            vkDestroyBuffer(dev, b.id, nullptr);
            vkFreeMemory(dev, b.mem, nullptr);
        }
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(ins, nullptr);
    }
};
