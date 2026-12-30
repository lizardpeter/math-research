// Deterministic moving-visibility study. Preserves the original panel-grid
// fixture and reuses its device setup in this standalone executable.
#define NOMINMAX
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
using namespace std;
using U = uint32_t;
constexpr U W = 2560, H = 1440, N = W * H;

struct Config {
    U count, kind, phase, reserved;
};
static_assert(sizeof(Config) == 16);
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

struct Scene {
    const char *name;
    U lights, kind;
};
constexpr Scene scenes[] = {{"single", 1, 0}, {"pair", 2, 0},   {"four", 4, 0},
                            {"broad", 8, 0},  {"grille", 8, 1}, {"layers", 8, 2},
                            {"slits", 8, 3},  {"cycle", 8, 4},  {"wipe", 8, 5}};
Config frame(Scene scene, U t) {
    return {scene.lights, scene.kind == 4 ? t / 6 : scene.kind, t, 0};
}
enum Method { Direct, Scan, Reject, Repair, PerLight, Division, Fused, Cached, Auto, Regional };
constexpr const char *names[] = {"direct",   "scan",  "reject", "repair", "perLight",
                                 "division", "fused", "cached", "auto",   "regional"};
constexpr int methods = sizeof(names) / sizeof(*names);
constexpr U phases = 24;

static int surface(int x, int y, Config c) {
    int t = int(c.phase);
    if (c.kind == 2 || (c.kind == 5 && x < 110 * t))
        return 1 + (((x + 4 * t) / 3 + y / 5) % 8);
    x -= 5 * t;
    if (abs(2 * x - 3 * y - 178) < 31)
        return 8;
    if ((x - 755) * (x - 755) + (y - 798) * (y - 798) < 287 * 287)
        return 6;
    return x > 1467 && x < 1985 && y + (x - 1467) / 3 > 434 && y < 1185 ? 3 : 0;
}

static bool aperture(int x, int y, Config c) {
    int u = x + 4096 + 7 * int(c.phase), v = y + 2048 - 3 * int(c.phase);
    if (c.kind == 3)
        return ((u + v / 3) % 53) < 5;
    if (c.kind == 1)
        return ((u + v / 4) % 29) < 18 && ((v + u / 7) % 41) < 35;
    return ((u + v / 4) % 431) >= 71 && ((v + u / 8) % 349) >= 44;
}

// Reconstruct the integer blocker test. For each visible emitter compute
// an exact-angle spherical edge integral in FP64 without the polynomial.
static double analytic(int x, int y, Config c, U packed) {
    const int layer = surface(x, y, c), gap = 1280 - 60 * layer;
    test((packed >> 24) == U(layer), "Wrong receiver layer");
    const double nx = (int(packed & 255) - 127.5) * (.15 / 127.5);
    const double ny = (int((packed >> 8) & 255) - 127.5) * (.15 / 127.5);
    const double z = gap / 320.0;
    double total = 0;
    U mask = 0;
    for (U l = 0; l < c.count; l++) {
        int cols = c.count <= 4 ? int(min(2u, c.count)) : 4;
        int rows = c.count <= 2 ? 1 : 2;
        int lx = 1280 + (2 * (int(l) % cols) + 1 - cols) * (1024 / cols) + int(c.phase) * 2;
        int ly = 720 + (2 * (int(l) / cols) + 1 - rows) * 288 + int(c.phase);
        int bx = ((2 * x + 1) * 480 + 2 * lx * (gap - 480)) / (2 * gap);
        int by = ((2 * y + 1) * 480 + 2 * ly * (gap - 480)) / (2 * gap);
        if (!aperture(bx, by, c))
            continue;
        mask |= 1u << l;
        double u = (lx - x - .5) / 320, v = (ly - y - .5) / 320;
        double X[] = {u - .5, u + .5, u + .5, u - .5}, Y[] = {v - .2, v - .2, v + .2, v + .2};
        for (int i = 0; i < 4; i++) {
            int j = (i + 1) % 4;
            double a = z * (Y[i] - Y[j]), b = z * (X[j] - X[i]), d = X[i] * Y[j] - Y[i] * X[j];
            double length = sqrt(a * a + b * b + d * d), g = X[i] * X[j] + Y[i] * Y[j] + z * z;
            total += .5 * atan2(length, g) * (nx * a + ny * b + d) / length;
        }
    }
    test(((packed >> 16) & 255) == mask, "Wrong shadow mask");
    return total / sqrt(1 + nx * nx + ny * ny);
}

struct Quality {
    double peak = 0, sample = 0, temporal = 0;
    vector<float> previous;
};

int main(int argc, char **argv) try {
    bool check = argc == 2 && string(argv[1]) == "--check";
    bool smoke = argc == 2 && string(argv[1]) == "--smoke";
    test(argc == 1 || smoke || check, "Options: --check or --smoke");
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
    cerr << prop.deviceName << " timestamp period " << prop.limits.timestampPeriod << " ns\n";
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
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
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
        return b;
    };

    const VkDeviceSize bytes = N * 4;
    constexpr U regions = 90;
    constexpr VkDeviceSize dispatchBytes =
        4 * sizeof(VkDispatchIndirectCommand) + 3 * regions * sizeof(U);
    Buf bufs[] = {createBuffer(bytes, false), createBuffer(bytes, false),
                  createBuffer(VkDeviceSize(N / 64) * 4 * 16, false),
                  createBuffer(bytes * 2 + dispatchBytes, true), createBuffer(dispatchBytes, false)};
    void *ptr;
    ok(vkMapMemory(dev, bufs[3].mem, 0, VK_WHOLE_SIZE, 0, &ptr));
    VkDescriptorSetLayoutBinding binds[4]{};
    for (U j = 0; j < 4; j++)
        binds[j] = {j, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 4;
    li.pBindings = binds;
    VkDescriptorSetLayout sl;
    ok(vkCreateDescriptorSetLayout(dev, &li, nullptr, &sl));
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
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
    for (U j = 0; j < 4; j++) {
        VkDescriptorBufferInfo bi{bufs[j == 3 ? 4 : j].id, 0, VK_WHOLE_SIZE};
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
    map<string, VkPipeline> pipelines;

    for (auto file : {"generate", "direct", "scan", "anchors", "reject", "repair", "perLight", "quick",
                      "choose", "fused", "cached", "partition", "regionFused", "regionQuick",
                      "regionAnchors", "regionRepair", "regionCached"}) {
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
        pipelines.emplace(file, pipeline);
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
    auto run = [&](Config cfg, int m, bool read) {
        start();
        vkCmdResetQueryPool(cb, timer, 0, 2);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
        auto dispatch = [&](const char *p, U gx, U gy) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at(p));
            vkCmdDispatch(cb, gx, gy, 1);
        };
        if (read) {
            // Poison the output in correctness runs to catch incomplete dispatches.
            vkCmdFillBuffer(cb, bufs[1].id, 0, bytes, 0x7fc00000u);
            barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timer, 0);
        if (m < Fused) {
            dispatch(m == Division ? "generate" : "quick", W / 16, H / 8);
            barrier(CS, CS, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }
        if (m == Fused)
            dispatch("fused", W / 16, H / 8);
        else if (m == Cached)
            dispatch("cached", W / 8, H / 8);
        else if (m == Direct || m == Scan || m == Division)
            dispatch(m == Scan ? "scan" : "direct", W / 16, H / 8);
        else if (m == Reject || m == Repair) {
            dispatch("anchors", W / 64, H / 32);
            barrier(CS, CS, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            dispatch(names[m], W / 16, H / 8);
        } else if (m == Auto || m == Regional) {
            dispatch(m == Auto ? "choose" : "partition", 1, 1);
            barrier(CS, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | CS, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
            // The generator and repair pass have identical dimensions.
            // Reuse command 2 for both, with the anchor pass in between.
            constexpr const char *full[] = {"fused", "quick", "anchors", "repair", "cached"};
            constexpr const char *part[] = {"regionFused", "regionQuick", "regionAnchors",
                                            "regionRepair", "regionCached"};
            constexpr U offsets[] = {0, 2, 1, 2, 3};
            for (U step = 0; step < 5; step++) {
                auto p = m == Regional ? part[step] : full[step];
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at(p));
                vkCmdDispatchIndirect(cb, bufs[4].id, offsets[step] * sizeof(VkDispatchIndirectCommand));
                if (step < 4)
                    barrier(CS, CS, VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        } else
            dispatch("perLight", W / 8, H / 8);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timer, 1);
        if (read) {
            barrier(CS, TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            for (U k = m >= Fused ? 1 : 0; k < 2; k++) {
                VkBufferCopy region{0, bytes * k, bytes};
                vkCmdCopyBuffer(cb, bufs[k].id, bufs[3].id, 1, &region);
            }
            if (m >= Auto) {
                VkBufferCopy region{0, bytes * 2, dispatchBytes};
                vkCmdCopyBuffer(cb, bufs[4].id, bufs[3].id, 1, &region);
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

    if (check || smoke) {
        vector<U> framePacked(N);
        vector<float> frameFloat(N);
        auto samples = framePacked.data();
        auto out = frameFloat.data();
        cout
            << "scene,method,frames,visible_fraction,changed_mask_fraction,depth_mismatch_fraction,"
               "peak_vs_direct,peak_vs_double,peak_error_change,chose_fused,chose_repair,chose_cached\n";
        vector<float> reference(N);
        vector<float> routes[3] = {vector<float>(N), vector<float>(N), vector<float>(N)};
        vector<U> controlInput(N);
        const U frames = smoke ? 2u : phases;
        for (auto scene : scenes) {
            array<Quality, methods> stats;
            for (auto &q : stats)
                q.previous.resize(N);
            uint64_t visible = 0, changed = 0, depthMismatch = 0;
            U picks[2][3]{};
            for (U t = 0; t < frames; t++) {
                Config c = frame(scene, t);
                vector<pair<U, double>> exact;
                for (int m = 0; m < methods; m++) {
                    run(c, m, true);
                    if (m < Fused)
                        memcpy(samples, ptr, bytes);
                    memcpy(out, static_cast<const char *>(ptr) + bytes, bytes);
                    if (m == Fused || m == Repair || m == Cached)
                        copy(out, out + N, routes[m == Fused ? 0 : m == Repair ? 1 : 2].begin());
                    if (m == Auto) {
                        VkDispatchIndirectCommand cmd[4];
                        memcpy(cmd, static_cast<const char *>(ptr) + bytes * 2, sizeof(cmd));
                        test((!!cmd[1].x == !!cmd[2].x) && (!!cmd[0].x + !!cmd[1].x + !!cmd[3].x == 1),
                             "Invalid route");
                        int route = cmd[0].x ? 0 : cmd[1].x ? 1 : 2;
                        picks[0][route]++;
                        test(equal(out, out + N, routes[route].begin()),
                             "Mismatch with selected shader");
                    }
                    if (m == Regional) {
                        U lists[12 + 3 * regions];
                        memcpy(lists, static_cast<const char *>(ptr) + bytes * 2, sizeof(lists));
                        test(lists[5] == lists[8] && lists[2] + lists[5] + lists[11] == regions,
                             "Invalid region count");
                        bool visited[regions]{};
                        for (U j = 0; j < 3; j++) {
                            U n = lists[j == 0 ? 2 : j == 1 ? 5 : 11];
                            test(n <= regions, "Too many regions");
                            picks[1][j] += n;
                            for (U i = 0; i < n; i++) {
                                U r = lists[12 + j * regions + i];
                                test(r < regions && !visited[r], "Unexpected or duplicate region");
                                visited[r] = true;
                                for (U y = 0; y < 160; y++) {
                                    U a = (160 * (r / 10) + y) * W + 256 * (r % 10);
                                    test(equal(out + a, out + a + 256, routes[j].begin() + a),
                                         "Regional routing mismatch");
                                }
                            }
                        }
                    }
                    if (m == 0) {
                        copy(out, out + N, reference.begin());
                        copy(samples, samples + N, controlInput.begin());
                        for (U k = t * 37 % 997; k < N; k += 997)
                            exact.push_back({k, analytic(k % W, k / W, c, samples[k])});
                        for (U k = 0; k < N; k++) {
                            U cell = ((k / W) & ~7u) * W + ((k % W) & ~7u) + 3 * W + 3;
                            U key = samples[k] >> 16, center = samples[cell] >> 16;
                            U bits = key & 255u;
                            while (bits) {
                                visible++;
                                bits &= bits - 1;
                            }
                            changed += ((key ^ center) & 255u) != 0;
                            depthMismatch += (key >> 8) != (center >> 8);
                        }
                    } else if (m < Fused)
                        test(equal(samples, samples + N, controlInput.begin()), "Different inputs");
                    if (m == Division)
                        test(equal(out, out + N, reference.begin()), "Projection changed lighting");
                    auto &q = stats[m];
                    for (auto [k, value] : exact)
                        q.sample = max(q.sample, abs(value - out[k]));
                    for (U k = 0; k < N; k++) {
                        test(isfinite(out[k]) && out[k] >= 0, "Invalid illumination");
                        if (((samples[k] >> 16) & 255u) == 0)
                            test(out[k] == 0, "Light leaked into a fully dark pixel");
                        float e = out[k] - reference[k];
                        q.peak = max(q.peak, abs(double(e)));
                        if (t)
                            q.temporal = max(q.temporal, abs(double(e) - q.previous[k]));
                        q.previous[k] = e;
                    }
                    test(q.peak < 1e-4 && q.sample < 1e-4 && q.temporal < 2e-4,
                         "Accuracy tolerance exceeded");
                }
            }
            double n = double(frames) * N;
            for (int m = 0; m < methods; m++) {
                auto &q = stats[m];
                cout << scene.name << "," << names[m] << "," << frames << ","
                     << visible / (n * scene.lights) << "," << changed / n << "," << depthMismatch / n
                     << "," << q.peak << "," << q.sample << "," << q.temporal;
                for (U n : picks[m == Regional ? 1 : 0])
                    cout << "," << (m >= Auto ? n : 0);
                cout << "\n";
            }
            cout.flush();
        }
    }
    if (!check) {
        // Use the same phase and inputs for all methods in a shuffled round.
        vector<Scene> tests(begin(scenes), end(scenes));
        vector<int> order;
        for (int m = 0; m < methods; m++)
            order.push_back(m);
        mt19937 gen(19225);
        cout << "scene,phase,method,total_ms\n";
        for (int round = -8; round < int(phases); round++) {
            shuffle(tests.begin(), tests.end(), gen);
            for (auto scene : tests) {
                shuffle(order.begin(), order.end(), gen);
                for (int m : order) {
                    U t = round < 0 ? U(round + 8) : U(round);
                    double ms = run(frame(scene, t), m, false);
                    if (round >= 0)
                        cout << scene.name << "," << t << "," << names[m] << "," << setprecision(9) << ms
                             << "\n";
                }
            }
        }
    }
    vkUnmapMemory(dev, bufs[3].mem);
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
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
