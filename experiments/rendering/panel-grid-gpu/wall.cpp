// Isolated Vulkan compute benchmark. See wall.slang for the receiver and light geometry.
#define NOMINMAX
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
using namespace std;
using U = uint32_t;
constexpr U W = 2560, H = 1440, N = W * H;
struct Config {
    U count;
    float height;
    U stride;
    float limit;
};
struct Buf {
    VkBuffer id;
    VkDeviceMemory mem;
};
static void ok(VkResult err) {
    if (err)
        throw runtime_error("VkResult " + to_string(int(err)));
}
static void test(bool cond, const char *msg) {
    if (!cond)
        throw runtime_error(msg);
}
static double norm(U k, U shift) {
    return (int((k >> shift) & 255) - 127.5) * (.04 / 127.5);
}
static double reference(U x, U y, Config c, U normal) {
    const double wx = (x + .5 - 1280) / 320., wy = (y + .5 - 720) / 320., z = c.height;
    double nx = norm(normal, 0), ny = norm(normal, 8), total = 0;
    for (U l = 0; l < c.count; l++) {
        double u = (c.count == 1 ? 0 : (l % 4) * 1.6 - 2.4) - wx,
               v = (c.count == 1 ? 0 : (l < 4 ? -.9 : .9)) - wy;
        double X[] = {u - .5, u + .5, u + .5, u - .5}, Y[] = {v - .2, v - .2, v + .2, v + .2};
        for (int i = 0; i < 4; i++) {
            int j = (i + 1) % 4;
            double a = z * (Y[i] - Y[j]), b = z * (X[j] - X[i]), d = X[i] * Y[j] - Y[i] * X[j];
            double s = sqrt(a * a + b * b + d * d), g = X[i] * X[j] + Y[i] * Y[j] + z * z;
            total += .5 * atan2(s, g) * (nx * a + ny * b + d) / s;
        }
    }
    return total / sqrt(1 + nx * nx + ny * ny);
}
int main() try {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance ins;
    ok(vkCreateInstance(&ici, nullptr, &ins));
    U num = 0;
    ok(vkEnumeratePhysicalDevices(ins, &num, nullptr));
    vector<VkPhysicalDevice> gpus(num);
    ok(vkEnumeratePhysicalDevices(ins, &num, gpus.data()));
    VkPhysicalDevice gpu{};
    VkPhysicalDeviceProperties prop{};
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
    auto mask = UINT64_MAX >> (64 - qs[family].timestampValidBits);
    cout << prop.deviceName << " timestamp period " << prop.limits.timestampPeriod << " ns\n";
    float priority = .5f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    VkDevice dev;
    ok(vkCreateDevice(gpu, &di, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    auto createBuffer = [&](VkDeviceSize size, bool host) {
        Buf b{};
        VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bc.size = size;
        bc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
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
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = i;
        ok(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        ok(vkBindBufferMemory(dev, b.id, b.mem, 0));
        return b;
    };
    const VkDeviceSize bytes = N * 4, gridBytes = VkDeviceSize(W / 2 + 1) * (H / 2 + 1) * 16;
    Buf bufs[] = {createBuffer(bytes, false), createBuffer(bytes, false), createBuffer(gridBytes, false),
                  createBuffer(bytes + gridBytes, true)};
    void *ptr;
    ok(vkMapMemory(dev, bufs[3].mem, 0, VK_WHOLE_SIZE, 0, &ptr));
    vector<U> normals(N);
    mt19937 noise(421);
    for (auto &p : normals)
        p = noise() & 65535;
    copy(normals.begin(), normals.end(), (U *)ptr);
    VkDescriptorSetLayoutBinding binds[3]{};
    for (U j = 0; j < 3; j++)
        binds[j] = {j, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 3;
    li.pBindings = binds;
    VkDescriptorSetLayout sl;
    ok(vkCreateDescriptorSetLayout(dev, &li, nullptr, &sl));
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &psz;
    VkDescriptorPool pool;
    ok(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
    VkDescriptorSetAllocateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    si.descriptorPool = pool;
    si.descriptorSetCount = 1;
    si.pSetLayouts = &sl;
    VkDescriptorSet set;
    ok(vkAllocateDescriptorSets(dev, &si, &set));
    for (U j = 0; j < 3; j++) {
        VkDescriptorBufferInfo bi{bufs[j].id, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = set;
        w.dstBinding = j;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
    }
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Config)};
    VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lc.setLayoutCount = 1;
    lc.pSetLayouts = &sl;
    lc.pushConstantRangeCount = 1;
    lc.pPushConstantRanges = &range;
    VkPipelineLayout layout;
    ok(vkCreatePipelineLayout(dev, &lc, nullptr, &layout));
    vector<VkPipeline> pipelines;
    for (auto file : {"full", "cubic", "grid", "polygrid", "finish", "polyfinish", "grid4", "polygrid4",
                      "finish4", "polyfinish4", "grid2", "finish2"}) {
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
        pc.layout = layout;
        pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.stage.module = module;
        pc.stage.pName = "main";
        VkPipeline pipeline;
        ok(vkCreateComputePipelines(dev, {}, 1, &pc, nullptr, &pipeline));
        pipelines.push_back(pipeline);
        vkDestroyShaderModule(dev, module, nullptr);
    }
    VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qc.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qc.queryCount = 2;
    VkQueryPool timer;
    ok(vkCreateQueryPool(dev, &qc, nullptr, &timer));
    VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    ci.queueFamilyIndex = family;
    ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool commands;
    ok(vkCreateCommandPool(dev, &ci, nullptr, &commands));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = commands;
    ca.commandBufferCount = 1;
    VkCommandBuffer cb;
    ok(vkAllocateCommandBuffers(dev, &ca, &cb));
    auto start = [&]() {
        ok(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        ok(vkBeginCommandBuffer(cb, &b));
    };
    auto submit = [&]() {
        ok(vkEndCommandBuffer(cb));
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cb;
        ok(vkQueueSubmit(queue, 1, &info, {}));
        ok(vkQueueWaitIdle(queue));
    };
    auto barrier = [&](U src, U dst, U before, U after) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = before;
        mb.dstAccessMask = after;
        vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };
    const U CS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, TR = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkBufferCopy copyArea{0, 0, bytes};
    start();
    vkCmdCopyBuffer(cb, bufs[3].id, bufs[0].id, 1, &copyArea);
    barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    submit();
    auto run = [&](Config cfg, U mode, bool fixedStride, bool read) {
        start();
        vkCmdResetQueryPool(cb, timer, 0, 2);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
        auto dispatch = [&](int p, U w, U h) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[p]);
            vkCmdDispatch(cb, (w + 15) / 16, (h + 7) / 8, 1);
        };
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timer, 0);
        if (cfg.stride == 1)
            dispatch(mode, W, H);
        else {
            U gridPass = (!fixedStride ? 2 : cfg.stride == 2 ? 10 : 6) + mode;
            U finalPass = (!fixedStride ? 4 : cfg.stride == 2 ? 11 : 8) + mode;
            dispatch(gridPass, W / cfg.stride + 1, H / cfg.stride + 1);
            barrier(CS, CS, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            dispatch(finalPass, W, H);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timer, 1);
        if (read) {
            barrier(CS, TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyBuffer(cb, bufs[1].id, bufs[3].id, 1, &copyArea);
            if (cfg.stride > 1) {
                VkBufferCopy cells{0, bytes,
                                   VkDeviceSize(W / cfg.stride + 1) * (H / cfg.stride + 1) * 16};
                vkCmdCopyBuffer(cb, bufs[2].id, bufs[3].id, 1, &cells);
            }
            barrier(TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_HOST_READ_BIT);
        }
        submit();
        uint64_t ticks[2];
        ok(vkGetQueryPoolResults(dev, timer, 0, 2, sizeof(ticks), ticks, 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double((ticks[1] - ticks[0]) & mask) * prop.limits.timestampPeriod / 1e6;
    };
    struct Method {
        Config c;
        U poly;
        bool fixedStride;
        vector<double> times;
        double fallback = 0, peak = 0, sampled = 0;
    };
    for (auto base : vector<Config>{{1, 2.5f, 1, .0001f}, {8, 2.5f, 1, .0001f}, {8, 1.f, 1, .0001f}}) {
        vector<Method> variants;
        for (U step : {1u, 4u, 2u})
            for (U poly : {0u, 1u}) {
                if (poly && (base.height < 2.5 || step == 2))
                    continue;
                if (step == 2 && base.height > 2)
                    continue;
                auto c = base;
                c.stride = step;
                variants.push_back({c, poly, false, {}});
                if (step > 1)
                    variants.push_back({c, poly, true, {}});
            }
        vector<float> control;
        auto out = (float *)ptr;
        for (auto &v : variants) {
            run(v.c, v.poly, v.fixedStride, true);
            if (control.empty())
                control.assign(out, out + N);
            for (U i = 0; i < N; i++) {
                test(isfinite(out[i]) && out[i] >= 0.f, "Non-finite or negative irradiance");
                v.peak = max(v.peak, abs(double(out[i]) - control[i]));
                if (i % 997 == 0)
                    v.sampled = max(v.sampled, abs(out[i] - reference(i % W, i / W, v.c, normals[i])));
            }
            test(v.peak < 1.e-4 && v.sampled < 1.e-4, "Test error budget exceeded");
            if (v.c.stride > 1) {
                U w = W / v.c.stride, h = H / v.c.stride, fail = 0;
                for (U j = 0; j < h; j++)
                    for (U i = 0; i < w; i++)
                        fail += out[N + 4 * (j * (w + 1) + i) + 3] > v.c.limit;
                v.fallback = double(fail) / (w * h);
            }
        }
        vector<U> order;
        for (U i = 0; i < variants.size(); i++)
            order.push_back(i);
        mt19937 seq(132);
        for (int rep = -12; rep < 51; rep++) {
            shuffle(order.begin(), order.end(), seq);
            for (U i : order) {
                auto &v = variants[i];
                double t = run(v.c, v.poly, v.fixedStride, false);
                if (rep >= 0)
                    v.times.push_back(t);
            }
        }
        for (auto &v : variants) {
            auto t = v.times;
            sort(t.begin(), t.end());
            cout << "lights " << v.c.count << " distance " << v.c.height << " step " << v.c.stride << " "
                 << (v.poly ? "cubic" : "base")
                 << (v.c.stride == 1 ? " direct"
                     : v.fixedStride ? " fixed"
                                     : " variable")
                 << " fallback " << v.fallback << " p10_ms " << t[5] << " median_ms " << t[25]
                 << " p90_ms " << t[45] << " max_vs_full " << v.peak << " max_vs_f64_sample "
                 << v.sampled << "\n";
        }
    }
    vkUnmapMemory(dev, bufs[3].mem);
    vkDestroyCommandPool(dev, commands, nullptr);
    vkDestroyQueryPool(dev, timer, nullptr);
    for (auto p : pipelines)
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
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
