// Synthetic depth footprint study. Build using bench.py in an x64 developer shell.
#define NOMINMAX
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <intrin.h>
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
constexpr U N = 131072;
constexpr int samples = 64;
struct Buf {
    VkBuffer id;
    VkDeviceMemory mem;
};
struct Config {
    U mask;
};
void ok(VkResult r) {
    if (r != VK_SUCCESS)
        throw runtime_error("VkResult " + to_string(int(r)));
}
void test(bool c, const char *msg) {
    if (!c)
        throw runtime_error(msg);
}
U addr(U q, U fields) {
    return (q & ~31u) * fields + (q & 31u);
}
enum Scene { Flat, Ramp, Rough };
string label(Scene s) {
    return s == Flat ? "flat" : s == Ramp ? "ramp" : "rough";
}
struct Receiver {
    int start, x, y;
};
struct Data {
    U tiles;
    vector<int> depth, rowDepth, inputs, summary, answer;
    vector<Receiver> rowInputs;
    Data(Scene scene, bool scatter, U n)
        : tiles(n), depth(n * 64), rowDepth(n * 64), inputs(N * 3), summary(n * 6), answer(N),
          rowInputs(N) {
        // Transpose only within each 256-tile block. Same logical tiles and
        // depth tap addresses, different placement of the 32 difficult ones.
        mt19937 random(72031);
        for (U logical = 0; logical < n; logical++) {
            U t = logical & 255;
            U id = (logical & ~255u) + (scatter ? 8 * (t & 31) + (t >> 5) : t);
            bool hard = t < 32 || scene == Rough;
            int base = 32000 + int(random() % 4000);
            int dx = scene == Flat ? 0 : 4 + int(random() % 7);
            int dy = scene == Flat ? 0 : 4 + int(random() % 7);
            if (random() & 1)
                dx = -dx;
            if (random() & 1)
                dy = -dy;
            int offset = hard ? 0 : ((random() & 1) ? 10 : -10);
            for (U q = id; q < N; q += n) {
                int r = base + int((q / n) % 3) - 1;
                U a = addr(q, 3);
                inputs[a] = r;
                inputs[a + 32] = dx;
                inputs[a + 64] = dy;
                rowInputs[q] = {r, dx, dy};
            }
            for (int i = 0; i < 64; i++) {
                int x = i % 8, y = i / 8;
                int noise = int(random() % 5) - 2;
                if (scene == Rough)
                    noise *= 11;
                if (i == 0 || i == 7 || i == 56)
                    noise = 0;
                if (hard && i == 1)
                    noise = -3;
                if (hard && i == 2)
                    noise = 3;
                int s = base + offset + dx * x + dy * y + noise;
                depth[addr(id, 64) + 32 * i] = s;
                rowDepth[id * 64 + i] = s;
            }
        }
        // Independent scalar result and summaries constructed in 64-bit arithmetic.
        for (U id = 0; id < n; id++) {
            auto p = rowDepth.data() + id * 64;
            int dx = p[7] - p[0], dy = p[56] - p[0];
            int64_t lo = INT64_MAX, hi = INT64_MIN;
            for (int i = 0; i < 64; i++) {
                int64_t v = 7LL * p[i] - (i % 8) * dx - (i / 8) * dy;
                lo = min(lo, v);
                hi = max(hi, v);
            }
            U a = addr(id, 4);
            summary[a] = int(lo);
            summary[a + 32] = int(hi);
            summary[a + 64] = dx;
            summary[a + 96] = dy;
            auto mm = minmax_element(p, p + 64);
            a = 4 * n + addr(id, 2);
            summary[a] = *mm.first;
            summary[a + 32] = *mm.second;
        }
        for (U q = 0; q < N; q++) {
            auto r = rowInputs[q];
            auto p = rowDepth.data() + (q % n) * 64;
            int c = 0;
            for (int i = 0; i < 64; i++)
                c += int64_t(p[i]) >= int64_t(r.start) + r.x * (i % 8) + r.y * (i / 8);
            answer[q] = c;
        }
    }
};
__forceinline int proof(const Data &d, U q, bool plane) {
    auto r = d.rowInputs[q];
    auto p = d.summary.data() +
             (plane ? addr(q & (d.tiles - 1), 4) : 4 * d.tiles + addr(q & (d.tiles - 1), 2));
    int a = plane ? 7 : 1;
    int sx = (plane ? p[64] : 0) - a * r.x, sy = (plane ? p[96] : 0) - a * r.y;
    int low = p[0] - a * r.start + 7 * (min(0, sx) + min(0, sy));
    int high = p[32] - a * r.start + 7 * (max(0, sx) + max(0, sy));
    return 64 * int(low >= 0) - int((low < 0) & (high >= 0));
}
struct Counts {
    U decided = 0, range = 0, packets = 0;
};
Counts checkProof(const Data &d) {
    Counts c;
    for (U q = 0; q < N; q += 8) {
        bool done = true;
        for (U j = q; j < q + 8; j++) {
            int a = proof(d, j, false), b = proof(d, j, true);
            test((a < 0 || a == d.answer[j]) && (b < 0 || b == d.answer[j]), "Bad decision");
            c.range += a >= 0;
            c.decided += b >= 0;
            done &= b >= 0;
        }
        c.packets += done;
    }
    return c;
}

using V = __m256i;
inline V load8(const int *p) {
    return _mm256_loadu_si256(reinterpret_cast<const V *>(p));
}
inline void store8(int *p, V v) {
    _mm256_storeu_si256(reinterpret_cast<V *>(p), v);
}
inline V splat(int x) {
    return _mm256_set1_epi32(x);
}
inline V add(V x, V y) {
    return _mm256_add_epi32(x, y);
}
inline V sub(V x, V y) {
    return _mm256_sub_epi32(x, y);
}
inline V times7(V x) {
    return sub(_mm256_slli_epi32(x, 3), x);
}
inline V minimum(V a, V b) {
    return _mm256_min_epi32(a, b);
}
inline V maximum(V a, V b) {
    return _mm256_max_epi32(a, b);
}
inline V gt(V x, V y) {
    return _mm256_cmpgt_epi32(x, y);
}

__forceinline int countRowTile(const int *p, Receiver r) {
    V x = _mm256_mullo_epi32(splat(r.x), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    V line = add(splat(r.start), x), dy = splat(r.y), hits = splat(0);
    for (int y = 0; y < 8; y++) {
        hits = add(hits, gt(line, load8(p + 8 * y)));
        line = add(line, dy);
    }
    // Each failure contributed -1.
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(hits), _mm256_extracti128_si256(hits, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return 64 + _mm_cvtsi128_si32(v);
}

// Scalar and one-tile-at-a-time AVX2. The latter uses 8 columns per register.
template <bool Simd, bool UsePlane> __declspec(noinline) void rowKernel(const Data &d, int *dst) {
#pragma loop(no_vector)
    for (U q = 0; q < N; q++) {
        if (UsePlane) {
            int hit = proof(d, q, true);
            if (hit >= 0) {
                dst[q] = hit;
                continue;
            }
        }
        auto r = d.rowInputs[q];
        auto p = d.rowDepth.data() + (q & (d.tiles - 1)) * 64;
        if constexpr (Simd) {
            dst[q] = countRowTile(p, r);
        } else {
            int c = 0;
#pragma loop(no_vector)
            for (int y = 0; y < 8; y++) {
                int start = r.start + y * r.y;
#pragma loop(no_vector)
                for (int x = 0; x < 8; x++)
                    c += p[y * 8 + x] >= start + r.x * x;
            }
            dst[q] = c;
        }
    }
}

// Other AVX2 layout. Each vector contains eight distinct tiles.
template <bool Plane> __declspec(noinline) void build8(Data &d) {
    for (U i = 0; i < d.tiles; i += 8) {
        auto a = d.depth.data() + addr(i, 64);
        auto b = d.summary.data() + (Plane ? addr(i, 4) : 4 * d.tiles + addr(i, 2));
        V dx = Plane ? sub(load8(a + 224), load8(a)) : splat(0);
        V dy = Plane ? sub(load8(a + 1792), load8(a)) : splat(0);
        V lo = splat(INT_MAX), hi = splat(INT_MIN), row = splat(0);
        for (int y = 0; y < 8; y++) {
            V pos = row;
            for (int x = 0; x < 8; x++) {
                V v = load8(a + (8 * y + x) * 32);
                if (Plane)
                    v = sub(times7(v), pos);
                lo = minimum(lo, v);
                hi = maximum(hi, v);
                pos = add(pos, dx);
            }
            row = add(row, dy);
        }
        store8(b, lo);
        store8(b + 32, hi);
        if (Plane) {
            store8(b + 64, dx);
            store8(b + 96, dy);
        }
    }
}

template <bool Min> inline int horizontal(V v) {
    auto combine = [](__m128i a, __m128i b) { return Min ? _mm_min_epi32(a, b) : _mm_max_epi32(a, b); };
    __m128i h = combine(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = combine(h, _mm_srli_si128(h, 8));
    h = combine(h, _mm_srli_si128(h, 4));
    return _mm_cvtsi128_si32(h);
}

// Native row layout for the hybrid path. No transpose of the depth array.
__declspec(noinline) void buildRows(Data &d) {
    for (U i = 0; i < d.tiles; i++) {
        auto p = d.rowDepth.data() + i * 64;
        auto b = d.summary.data() + addr(i, 4);
        int dx = p[7] - p[0], dy = p[56] - p[0];
        V base = _mm256_mullo_epi32(splat(dx), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        V lo = splat(INT_MAX), hi = splat(INT_MIN);
        for (int y = 0; y < 8; y++) {
            V v = sub(times7(load8(p + 8 * y)), base);
            lo = minimum(lo, v);
            hi = maximum(hi, v);
            base = add(base, splat(dy));
        }
        b[0] = horizontal<true>(lo);
        b[32] = horizontal<false>(hi);
        b[64] = dx;
        b[96] = dy;
    }
}

template <int Kind, bool Hybrid = false>
__declspec(noinline) void packetKernel(const Data &d, int *dst) {
    for (U q = 0; q < N; q += 8) {
        auto r = d.inputs.data() + addr(q, 3);
        U i = q & (d.tiles - 1);
        V line = load8(r), dx = load8(r + 32), dy = load8(r + 64);
        V fixed = splat(0), known = splat(0);
        if constexpr (Kind != 0) {
            auto p = d.summary.data() + (Kind == 2 ? addr(i, 4) : 4 * d.tiles + addr(i, 2));
            V zero = splat(0);
            V base = Kind == 2 ? times7(line) : line;
            V sx = Kind == 2 ? sub(load8(p + 64), times7(dx)) : sub(zero, dx);
            V sy = Kind == 2 ? sub(load8(p + 96), times7(dy)) : sub(zero, dy);
            V low = add(sub(load8(p), base), times7(add(minimum(sx, zero), minimum(sy, zero))));
            V high = add(sub(load8(p + 32), base), times7(add(maximum(sx, zero), maximum(sy, zero))));
            V lit = gt(low, splat(-1));
            known = _mm256_or_si256(lit, gt(zero, high));
            fixed = _mm256_and_si256(lit, splat(64));
            if (_mm256_movemask_epi8(known) == -1) {
                store8(dst + q, fixed);
                continue;
            }
        }
        if constexpr (Hybrid) {
            // Vectorize the proofs across tiles. Reassign the eight lanes to
            // columns within a single unresolved tile during fallback.
            store8(dst + q, fixed);
            unsigned long todo = 0xffu ^ unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(known)));
            while (todo) {
                unsigned long j;
                _BitScanForward(&j, todo);
                dst[q + j] =
                    countRowTile(d.rowDepth.data() + (i + j) * 64, {r[j], r[32 + j], r[64 + j]});
                todo &= todo - 1;
            }
            continue;
        }
        V hits = splat(64);
        auto a = d.depth.data() + addr(i, 64);
        for (int y = 0; y < 8; y++) {
            V ref = line;
            for (int x = 0; x < 8; x++) {
                hits = add(hits, gt(ref, load8(a + (8 * y + x) * 32)));
                ref = add(ref, dx);
            }
            line = add(line, dy);
        }
        if (Kind != 0)
            hits = _mm256_blendv_epi8(hits, fixed, known);
        store8(dst + q, hits);
    }
}

void cpuFeatures() {
    int r[4];
    __cpuid(r, 1);
    test((r[2] & (1 << 27)) && (_xgetbv(0) & 6) == 6, "OS must support AVX state");
    __cpuidex(r, 7, 0);
    test((r[1] & (1 << 5)) != 0, "AVX2 required");
}
template <class Fn> void sweep(Fn function) {
    for (auto s : {Flat, Ramp, Rough})
        for (U n : {2048u, N})
            for (bool scattered : {false, true}) {
                if (s == Rough && scattered)
                    continue;
                Data d(s, scattered, n);
                Counts c = checkProof(d);
                test(c.decided == (s == Rough ? 0 : 7 * N / 8) && c.range == (s == Flat ? 7 * N / 8 : 0),
                     "Unexpected distribution");
                string key = label(s) + "," + to_string(n) + "," +
                             (s == Rough  ? "mixed"
                              : scattered ? "scattered"
                                          : "grouped");
                function(key, d, c);
            }
}
void runCpu(int rounds) {
    cpuFeatures();
    vector<int> out(N);
    vector<string> methods = {"scalar", "row",        "rowPlane",   "direct", "rangeTest",
                              "plane",  "freshPlane", "freshRange", "hybrid", "freshHybrid"};
    mt19937 rng(2589);
    cout << "scene,tiles,layout,round,method,microseconds\n";
    sweep([&](const string &key, Data &d, Counts c) {
        vector<int> expected = d.summary;
        fill(d.summary.begin(), d.summary.end(), -1);
        build8<true>(d);
        build8<false>(d);
        test(d.summary == expected, "CPU bound construction");
        fill_n(d.summary.begin(), 4 * d.tiles, -1);
        buildRows(d);
        test(d.summary == expected, "Row summary construction");
        for (int round = -3; round < rounds; round++) {
            shuffle(methods.begin(), methods.end(), rng);
            for (auto &m : methods) {
                if (round == -3)
                    fill(out.begin(), out.end(), -1);
                auto start = chrono::steady_clock::now();
                if (m == "scalar")
                    rowKernel<false, false>(d, out.data());
                else if (m == "row")
                    rowKernel<true, false>(d, out.data());
                else if (m == "rowPlane")
                    rowKernel<true, true>(d, out.data());
                else if (m == "hybrid" || m == "freshHybrid") {
                    if (m == "freshHybrid")
                        buildRows(d);
                    packetKernel<2, true>(d, out.data());
                } else if (m == "direct")
                    packetKernel<0>(d, out.data());
                else if (m == "rangeTest" || m == "freshRange") {
                    if (m == "freshRange")
                        build8<false>(d);
                    packetKernel<1>(d, out.data());
                } else {
                    if (m == "freshPlane")
                        build8<true>(d);
                    packetKernel<2>(d, out.data());
                }
                auto end = chrono::steady_clock::now();
                if (round == -3)
                    test(out == d.answer, "Incorrect CPU answer");
                if (round >= 0)
                    cout << key << "," << round << "," << m << ","
                         << chrono::duration<double, micro>(end - start).count() << "\n";
            }
        }
        test(out == d.answer && d.summary == expected, "Bad CPU results after timing");
    });
}

bool enableStats(VkPhysicalDevice gpu, VkDeviceCreateInfo &di,
                 VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR &feature) {
    U n = 0;
    ok(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr));
    vector<VkExtensionProperties> all(n);
    ok(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, all.data()));
    static const char *name = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    for (auto &p : all)
        if (!strcmp(p.extensionName, name)) {
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &feature;
            vkGetPhysicalDeviceFeatures2(gpu, &features);
            if (!feature.pipelineExecutableInfo)
                return false;
            di.enabledExtensionCount = 1;
            di.ppEnabledExtensionNames = &name;
            di.pNext = &feature;
            return true;
        }
    return false;
}
void inspect(VkDevice dev, VkPipeline pipeline, const char *name) {
    auto describe = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(
        dev, "vkGetPipelineExecutablePropertiesKHR");
    auto query = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(
        dev, "vkGetPipelineExecutableStatisticsKHR");
    test(describe && query, "Statistics unavailable");
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    info.pipeline = pipeline;
    U n = 0;
    ok(describe(dev, &info, &n, nullptr));
    vector<VkPipelineExecutablePropertiesKHR> props(
        n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    ok(describe(dev, &info, &n, props.data()));
    for (U i = 0; i < n; i++) {
        VkPipelineExecutableInfoKHR exe{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        exe.pipeline = pipeline;
        exe.executableIndex = i;
        U count = 0;
        ok(query(dev, &exe, &count, nullptr));
        vector<VkPipelineExecutableStatisticKHR> stats(
            count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        ok(query(dev, &exe, &count, stats.data()));
        for (auto &s : stats) {
            cout << name << "," << i << "," << quoted(s.name) << ",";
            switch (s.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                cout << s.value.u64;
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                cout << s.value.i64;
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
                cout << s.value.f64;
                break;
            default:
                cout << s.value.b32;
            }
            cout << "\n";
        }
    }
}

void runGpu(bool stats, bool audit, int rounds) {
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
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &sg;
    vkGetPhysicalDeviceProperties2(gpu, &props);
    test((sg.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) &&
             (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT),
         "Subgroup ballots required");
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
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feature{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    bool capture = stats && enableStats(gpu, di, feature);
    if (stats) {
        cout << "pipeline,executable,statistic,value\n";
        if (!capture) {
            cerr << "No pipeline statistics available\n";
            vkDestroyInstance(ins, nullptr);
            return;
        }
    }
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
    Buf bufs[] = {createBuffer(bytes * 64, false), createBuffer(bytes * 3, false),
                  createBuffer(bytes * 6, false),  createBuffer(bytes, false),
                  createBuffer(bytes * 131, true), createBuffer(bytes * 64, false)};
    void *ptr;
    ok(vkMapMemory(dev, bufs[4].mem, 0, VK_WHOLE_SIZE, 0, &ptr));
    VkDescriptorSetLayoutBinding binds[5]{};
    for (U j = 0; j < 5; j++)
        binds[j] = {j, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 5;
    li.pBindings = binds;
    VkDescriptorSetLayout sl;
    ok(vkCreateDescriptorSetLayout(dev, &li, nullptr, &sl));
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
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
    for (U j = 0; j < 5; j++) {
        VkDescriptorBufferInfo bi{bufs[j == 4 ? 5 : j].id, 0, VK_WHOLE_SIZE};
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

    for (auto file : {"direct", "full", "rangeTest", "plane", "fullPlane", "census", "buildRange",
                      "buildPlane", "wide", "widePlane", "buildWide"}) {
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
        if (capture)
            pc.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        pc.layout = layout;
        pc.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.stage.module = module;
        pc.stage.pName = "main";
        VkPipeline pipeline;
        ok(vkCreateComputePipelines(dev, {}, 1, &pc, nullptr, &pipeline));
        if (capture)
            inspect(dev, pipeline, file);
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

    if (!stats) {
        mt19937 rng(7449);
        vector<string> methods = {"direct",     "full",       "rangeTest", "plane",     "fullPlane",
                                  "freshPlane", "freshRange", "wide",      "widePlane", "freshWide"};
        if (audit)
            cout << "scene,tiles,layout,queries,minmax_proven,plane_proven,all_proven_packets8,subgroup_"
                    "size,lanes_in_all_proven_subgroups,lanes_in_mixed_subgroups\n";
        else
            cout << "scene,tiles,layout,round,method,microseconds\n";
        sweep([&](const string &key, Data &d, Counts c) {
            Config cfg{d.tiles - 1};
            vector<int> packed4(d.depth.size());
            for (U i = 0; i < d.tiles; i++)
                for (U j = 0; j < 64; j++)
                    packed4[4 * (addr(i, 16) + 32 * (j / 4)) + j % 4] = d.rowDepth[i * 64 + j];
            memcpy((char *)ptr + 67 * bytes, packed4.data(), packed4.size() * 4);
            memcpy(ptr, d.depth.data(), 4 * d.depth.size());
            memcpy((char *)ptr + 64 * bytes, d.inputs.data(), 3 * bytes);
            start();
            VkBufferCopy depthCopy{0, 0, d.depth.size() * sizeof(int)},
                inputCopy{64 * bytes, 0, 3 * bytes};
            vkCmdCopyBuffer(cb, bufs[4].id, bufs[0].id, 1, &depthCopy);
            vkCmdCopyBuffer(cb, bufs[4].id, bufs[1].id, 1, &inputCopy);
            VkBufferCopy wideCopy{67 * bytes, 0, packed4.size() * sizeof(int)};
            vkCmdCopyBuffer(cb, bufs[4].id, bufs[5].id, 1, &wideCopy);
            vkCmdFillBuffer(cb, bufs[2].id, 0, d.summary.size() * 4, 0xffffffff);
            barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            auto bind = [&]() {
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0,
                                        nullptr);
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfg), &cfg);
            };
            auto dispatch = [&](const string &name, U count) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at(name));
                vkCmdDispatch(cb, count / 128, 1, 1);
            };
            auto sync = [&]() {
                barrier(CS, CS, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            };
            auto copyOut = [&](U source, VkDeviceSize len) {
                barrier(CS, TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                VkBufferCopy region{0, 0, len};
                vkCmdCopyBuffer(cb, bufs[source].id, bufs[4].id, 1, &region);
                barrier(TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_HOST_READ_BIT);
            };
            bind();
            dispatch("buildRange", d.tiles);
            sync();
            dispatch("buildPlane", d.tiles);
            sync();
            copyOut(2, d.summary.size() * 4);
            submit();
            test(!memcmp(ptr, d.summary.data(), d.summary.size() * 4), "GPU summary mismatch");
            if (audit) {
                start();
                bind();
                vkCmdFillBuffer(cb, bufs[2].id, 0, d.tiles * 16, 0xffffffff);
                barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                dispatch("buildWide", d.tiles);
                sync();
                copyOut(2, d.tiles * 16);
                submit();
                test(!memcmp(ptr, d.summary.data(), d.tiles * 16), "Wide summary mismatch");
            }
            auto run = [&](string m, bool read) {
                start();
                vkCmdResetQueryPool(cb, timer, 0, 2);
                bind();
                if (read) {
                    vkCmdFillBuffer(cb, bufs[3].id, 0, bytes, 0xffffffff);
                    barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                }
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timer, 0);
                if (m == "freshWide") {
                    dispatch("buildWide", d.tiles);
                    sync();
                    m = "widePlane";
                } else if (m == "freshPlane" || m == "freshRange") {
                    bool plane = m == "freshPlane";
                    dispatch(plane ? "buildPlane" : "buildRange", d.tiles);
                    sync();
                    m = plane ? "plane" : "rangeTest";
                }
                dispatch(m, N);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timer, 1);
                if (read)
                    copyOut(3, bytes);
                submit();
                uint64_t ticks[2];
                ok(vkGetQueryPoolResults(dev, timer, 0, 2, sizeof(ticks), ticks, 8,
                                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                return double((ticks[1] - ticks[0]) & mask) * prop.limits.timestampPeriod / 1e3;
            };
            if (audit) {
                for (auto &m : methods) {
                    run(m, true);
                    test(!memcmp(ptr, d.answer.data(), bytes), "GPU query mismatch");
                }
                run("census", true);
                U empty = 0, mixed = 0, size = 0;
                auto p = static_cast<const U *>(ptr);
                for (U q = 0; q < N; q++) {
                    U active = (p[q] & 65535u) / 2;
                    size = p[q] >> 16;
                    test(size == sg.subgroupSize && active <= size &&
                             (p[q] & 1) == U(proof(d, q, true) < 0),
                         "Bad subgroup audit");
                    empty += !active;
                    mixed += active > 0 && active < size;
                }
                cout << key << "," << N << "," << c.range << "," << c.decided << "," << c.packets << ","
                     << size << "," << empty << "," << mixed << "\n";
            } else {
                for (int r = -8; r < rounds; r++) {
                    shuffle(methods.begin(), methods.end(), rng);
                    for (auto &m : methods) {
                        double us = run(m, false);
                        if (r >= 0)
                            cout << key << "," << r << "," << m << "," << us << "\n";
                    }
                }
            }
        });
    }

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

int main(int argc, char **argv) try {
    cout << setprecision(10);
    test(argc == 2 || argc == 3, "Use cpu, gpu, audit or stats and optional number of rounds");
    string task = argv[1];
    int rounds = argc == 3 ? stoi(argv[2]) : 17;
    test(rounds > 0, "Use at least one round");
    if (task == "cpu")
        runCpu(rounds);
    else if (task == "gpu" || task == "audit" || task == "stats")
        runGpu(task == "stats", task == "audit", rounds);
    else
        throw runtime_error("Unknown task");
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
