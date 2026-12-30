#include "reference.hpp"
#include <tuple>
#include <memory>
#include "attachment.hpp"
#ifdef TERRACES
#include "ranks.hpp"
#ifdef BORDERS
#include "borders.hpp"
#endif
#endif

struct Path {
    string name;
    int source, proof;
};
struct Renderer : Atlas {
    VkQueryPool extra{};
    unique_ptr<Attachment> attachment;
    explicit Renderer(const vector<string> &names, bool stats, bool codes)
        : Atlas(names, stats, true, codes) {
        if (codes)
            attachment = make_unique<Attachment>(*this);
        U count = 0;
        ok(vkEnumeratePhysicalDevices(ins, &count, nullptr));
        vector<VkPhysicalDevice> devices(count);
        ok(vkEnumeratePhysicalDevices(ins, &count, devices.data()));
        for (auto d : devices) {
            VkPhysicalDeviceSubgroupProperties subgroups{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            properties.pNext = &subgroups;
            vkGetPhysicalDeviceProperties2(d, &properties);
            if (properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                test(subgroups.subgroupSize == 32 &&
                         (subgroups.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
                         (subgroups.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT),
                     "32-lane arithmetic required");
                break;
            }
        }
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 5;
        ok(vkCreateQueryPool(dev, &info, nullptr, &extra));
    }
    ~Renderer() { vkDestroyQueryPool(dev, extra, nullptr); }

    void toDepth() {
        // Complete all pair stores before the copy. If summaries were
        // generated at the same time they must be visible to the consumer.
        barrier(CS, TR | CS, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.oldLayout =
            uploaded ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = image;
        ib.subresourceRange = sub;
        ib.srcAccessMask = uploaded ? VK_ACCESS_SHADER_READ_BIT : 0;
        ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, uploaded ? CS : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, TR, 0, 0,
                             nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        region.imageExtent = {width, width, 1};
        vkCmdCopyBufferToImage(cb, bufs[0].id, image, ib.newLayout, 1, &region);
        ib.oldLayout = ib.newLayout;
        ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, TR, CS, 0, 0, nullptr, 0, nullptr, 1, &ib);
        uploaded = true;
    }
    void stamp(U k) {
        vkCmdWriteTimestamp(
            cb, k ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, extra,
            k);
    }
    array<double, 4> parts{};
    double measure(const Path &m, int which, int t, bool profile = false, bool debug = false,
                   int read = -1) {
        start();
        if (read >= 0) {
            for (int i = 0; i < 4; i++)
                vkCmdFillBuffer(cb, bufs[i].id, 0, VK_WHOLE_SIZE, 0xffffffffu);
            barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        U value = 8 * which + t;
        if (profile) {
            vkCmdResetQueryPool(cb, extra, 0, 5);
            stamp(0);
        } else
            beginTime();
        bindAll();
        VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT;
        if (attachment)
            stages |= VK_SHADER_STAGE_FRAGMENT_BIT;
        vkCmdPushConstants(cb, full, stages, 0, sizeof(value), &value);
        if (m.source == 3)
            attachment->draw();
#ifdef BORDERS
        else if (m.source >= 6)
            runShader("pack" + to_string(m.source - 4), (padded*padded)/4);
#endif
        else if (m.source >= 4)
            runShader("pack" + to_string(m.source - 4), m.source == 4 ? pixels / 2 : pixels / 4);
        else
            runShader("raster" + to_string(m.source), pixels / 2);
        if (profile)
            stamp(1);
        if (m.source < 3)
            toDepth();
        else if (m.source >= 4)
            sync();
        if (profile)
            stamp(2);
        if (m.proof && m.source != 2) {
            runShader("build", tiles);
            sync();
        }
        if (m.proof == 2) {
            runShader("widen", tiles);
            sync();
        }
        if (profile)
            stamp(3);
        runShader((debug ? "audit_" : "") + m.name, total);
        if (profile)
            stamp(4);
        else
            endTime();
        if (read == 0 && m.source == 3) {
            sync();
            runShader("inspect", pixels);
        }
        if (read >= 0)
            readback(U(read), read == 0 ? 4 * pixels : read == 3 ? 4 * total : 8 * tiles);
        submit();
        if (!profile)
            return elapsed();
        uint64_t ticks[5];
        ok(vkGetQueryPoolResults(dev, extra, 0, 5, sizeof(ticks), ticks, 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double sum = 0;
        for (int i = 0; i < 4; i++) {
            parts[i] = double((ticks[i + 1] - ticks[i]) & mask) * prop.limits.timestampPeriod / 1e3;
            sum += parts[i];
        }
        return sum;
    }
    void verify(int scene, int t, const vector<Path> &menu, vector<U> &previous) {
        Reference ref(scene, t, previous);
        bool seen[8]{}, blocksDone[8]{}, wideDone[8]{};
        for (const auto &m : menu) {
            if (!seen[m.source]) {
                measure(m, scene, t, false, false, 0);
#ifdef TERRACES
#ifdef BORDERS
                if(m.source>=6) checkBorders(ref,scene,m.source,static_cast<const U*>(ptr));
                else
#endif
                if(m.source>=5) checkRanks(ref,scene,m.source,static_cast<const U*>(ptr));
                else
#endif
                checkData(ref, scene, t, m.source, static_cast<const U *>(ptr));
                seen[m.source] = true;
            }
            for (int i = 1; i <= m.proof; i++) {
                bool &done = (i == 1 ? blocksDone : wideDone)[m.source];
                if (done)
                    continue;
                measure(m, scene, t, false, false, i);
                auto values = static_cast<const float *>(ptr);
                const auto &cells = i == 1 ? ref.cells : ref.expanded;
                for (U j = 0; j < tiles; j++)
                    test(65536 * values[2 * j] == cells[j].lo &&
                             65536 * values[2 * j + 1] == cells[j].hi,
                         "bounds");
                done = true;
            }
            measure(m, scene, t, false, true, 3);
            auto scores = static_cast<const U *>(ptr);
            for (U q = 0; q < total; q++) {
                U expected = ref.visible[q] | (ref.routes[m.proof][q] << 16);
                if (scores[q] != expected) {
                    cerr << paths[scene] << " phase " << t << " " << m.name << " id " << q
                         << " got " << scores[q] << " expected " << expected << "\n";
                    throw runtime_error("visibility or route");
                }
            }
            measure(m, scene, t, false, false, 3);
            if (memcmp(ptr, ref.rgba.data(), 4 * total))
                throw runtime_error("RGBA8 mismatch " + m.name);
        }
        // Exercise the separate instrumented command as well.
        measure(menu.back(), scene, t, true, false, 3);
        test(!memcmp(ptr, ref.rgba.data(), 4 * total), "instrumented output");
        cout << paths[scene] << "," << t << "," << ref.total << "," << ref.partial << ","
             << ref.ties << "," << ref.solved[1] << "," << ref.solved[2] << "," << ref.centerError
             << "," << ref.changed << "," << menu.size() * total << ",0,0";
        if (attachment)
#ifdef TERRACES
            cout<<","<<thresholdsFor(scene).size()<<","<<wrongSeven(ref,scene,t);
#else
            cout << "," << certified(scene, t) << "," << wrongBinary(ref, scene, t);
#endif
#ifdef BORDERS
        auto seam=seamControl(ref,scene,t);
        cout<<","<<bitBorder(scene)<<","<<seam.first<<","<<seam.second;
#endif
        cout << "\n";
        previous.swap(ref.rgba);
    }
};
int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats, train launch or held launch");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    test(((stats || check) && argc == 2) || (argc == 3 && (task == "train" || task == "held")),
         "arguments");
    ifstream plan("plan.txt");
    vector<Path> menu;
    vector<string> names = {"raster0", "raster1", "raster2", "build", "widen"};
    bool codes = false;
    Path path;
    while (plan >> path.name >> path.source >> path.proof) {
        test(path.source >= 0 && path.source <= 7 && path.proof >= 0 && path.proof <= 2,
             "configuration");
        codes |= path.source >= 3;
        menu.push_back(path);
        names.push_back(path.name);
        names.push_back("audit_" + path.name);
    }
    test(plan.eof() && !menu.empty(), "manifest");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    if (codes)
        for (string key : {"pack0", "pack1", "pack2", "pack3", "inspect"})
            names.push_back(key);
    Renderer gpu(names, stats, codes);
    if (stats)
        return 0;
    if (check) {
        cout
            << "path,phase,visibility_sum,partial,ties,box_solved,wide_solved,wrong_center,changed,"
               "pixel_checks,rgba_errors,visibility_errors";
        if (codes)
#ifdef TERRACES
            cout<<",thresholds,wrong_seven";
#else
            cout << ",certified,wrong_binary";
#endif
#ifdef BORDERS
        cout<<",binary,crossing,wrong_level";
#endif
        cout << "\n";
        for (int s = 0; s < int(paths.size()); s++) {
            vector<U> previous;
            for (int t = 0; t < 8; t++)
                gpu.verify(s, t, menu, previous);
        }
        return 0;
    }
    int launch = stoi(argv[2]);
    test(launch >= 1 && launch <= 5, "launch range");
    mt19937 rng(91241 + launch);
    vector<int> order = task == "train" ? vector<int>{0, 1, 2} : vector<int>{3, 4, 5, 6, 7};
    shuffle(order.begin(), order.end(), rng);
    cout << setprecision(12) << "path,phase,method,round,us,raster,transfer,summary,screen\n";
    auto base = find_if(menu.begin(), menu.end(), [](const Path &p) { return p.name == "tile"; });
    test(base != menu.end(), "missing control");
    Path baseline = *base;
    for (int scene : order) {
        // Condition the device without forcing clock or power settings.
        for (int i = 0; i < 160; i++)
            gpu.measure(baseline, scene, i % 8);
        for (int round = -2; round <= 5; round++) {
            shuffle(menu.begin(), menu.end(), rng);
            for (const auto &m : menu) {
                for (int t = 0; t < 8; t++) {
                    double time = gpu.measure(m, scene, t, round == 5);
                    if (round < 0)
                        continue;
                    cout << paths[scene] << "," << t << "," << m.name << "," << round << ","
                         << time;
                    if (round == 5)
                        for (double part : gpu.parts)
                            cout << "," << part;
                    else
                        cout << ",,,,";
                    cout << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &err) {
    cerr << err.what() << "\n";
    return 1;
}
