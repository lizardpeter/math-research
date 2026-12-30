// Dispatch arguments live in their own allocation so that the output
// shader never writes to the command stream it is currently consuming.
struct Arguments {
    Atlas &a;
    VkBuffer buf{};
    VkDeviceMemory mem{};
    explicit Arguments(Atlas &atlas) : a(atlas) {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = 64;
        bi.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        ok(vkCreateBuffer(a.dev, &bi, nullptr, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(a.dev, buf, &req);
        U count = 0;
        ok(vkEnumeratePhysicalDevices(a.ins, &count, nullptr));
        vector<VkPhysicalDevice> list(count);
        ok(vkEnumeratePhysicalDevices(a.ins, &count, list.data()));
        VkPhysicalDevice gpu{};
        for (auto g : list) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(g, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                gpu = g;
                break;
            }
        }
        test(gpu != VK_NULL_HANDLE, "discrete GPU");
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(gpu, &props);
        U i = 0;
        while (i < props.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << i)) ||
                !(props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            i++;
        test(i < props.memoryTypeCount, "argument buffer");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = i;
        ok(vkAllocateMemory(a.dev, &ai, nullptr, &mem));
        ok(vkBindBufferMemory(a.dev, buf, mem, 0));
    }
    ~Arguments() {
        vkDestroyBuffer(a.dev, buf, nullptr);
        vkFreeMemory(a.dev, mem, nullptr);
    }
    double select(U n, bool scaled, U side, U &votes, U &used) {
        U groups = n / 128;
        test((groups & (groups - 1)) == 0 && groups <= 65535, "sample span");
        U config = groups + (scaled ? 65536u : 0u);
        a.start();
        a.bindAll();
        vkCmdPushConstants(a.cb, a.full, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &config);
        a.beginTime();
        a.runShader("pilot", 128);
        a.barrier(a.CS, a.TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy copy{0, 0, 64};
        vkCmdCopyBuffer(a.cb, a.bufs[3].id, buf, 1, &copy);
        a.barrier(a.TR, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | a.CS | a.TR,
                  VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                  VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                      VK_ACCESS_TRANSFER_READ_BIT);
        U offset = 0;
        for (auto m : {"reduce32", "reduce128", "hybrid", "full"}) {
            vkCmdBindPipeline(a.cb, VK_PIPELINE_BIND_POINT_COMPUTE, a.pipelines.at(m));
            vkCmdDispatchIndirect(a.cb, buf, offset);
            offset += 12;
            a.sync();
        }
        a.endTime();
        a.readback(3, 4 * n);
        VkBufferCopy extra{0, 4ull * n, 64};
        vkCmdCopyBuffer(a.cb, buf, a.bufs[4].id, 1, &extra);
        a.barrier(a.TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_HOST_READ_BIT);
        a.submit();
        auto args = static_cast<const U *>(a.ptr) + n;
        votes = args[12];
        used = args[13];
        test(votes <= 128 && args[14] == side && args[15] == groups, "pilot output");
        test(used == U(votes >= 72 && (!scaled || n * 8 >= side * side)), "choice");
        test(args[0] == used * (side / 32) && args[3] == used * (side / 512) &&
                 args[6] == used * groups && args[9] == (1 - used) * groups,
             "dispatch shape");
        return a.elapsed();
    }
};
const vector<string> dispatchMethods{"full", "hybrid", "sample", "scaled"};
vector<string> dispatchScenes() {
    auto names = scenes;
    names.push_back("patch");
    names.push_back("strip");
    return names;
}

int main(int argc, char **argv) try {
    test(argc >= 2, "command");
    string cmd = argv[1];
    bool check = cmd == "check", stats = cmd == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a({"reduce32", "reduce128", "pilot", "full", "hybrid"}, stats, true);
    if (stats)
        return 0;
    test(check || (cmd == "run" && argc == 3), "command");
    Arguments indirect(a);
    cout << setprecision(12);
    cout << (check ? "case,method,count,side,votes,used,wrong\n" : "case,round,method,us\n");
    mt19937 gen(check ? 0 : 3217 + stoul(argv[2]));
    auto order = dispatchScenes();
    if (!check)
        shuffle(order.begin(), order.end(), gen);
    for (auto name : order) {
        bool newPattern = name == "patch" || name == "strip";
        Fixture f(newPattern ? "contact" : name);
        if (newPattern) {
            int limit = name == "patch" ? 1229 : 384;
            for (int y = 0; y < f.side; y++)
                for (int x = limit; x < f.side; x++) {
                    double t = ((x + 2 * y) / 16) & 1 ? 2.6 : 9.4;
                    double A = double(farZ) / (farZ - nearZ);
                    f.depth[y * Atlas::width + x] = float(A - A * nearZ / t);
                }
        }
        f.stage(a);
        issue(a, "full", Atlas::total, f.side, true);
        auto p = static_cast<const float *>(a.ptr);
        vector<float> ref(p, p + Atlas::total);
        for (float x : ref)
            test(x >= 0 && x <= 1, "reference");
        vector<pair<string, U>> jobs;
        for (U b : {1, 8})
            for (auto &m : dispatchMethods)
                jobs.emplace_back(m, b);
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            if (!check)
                shuffle(jobs.begin(), jobs.end(), gen);
            for (auto [m, b] : jobs) {
                U n = N * b, votes = 0, active = U(m == "hybrid");
                double us = (m == "sample" || m == "scaled")
                                ? indirect.select(n, m == "scaled", f.side, votes, active)
                                : issue(a, m, n, f.side, check);
                test(memcmp(ref.data(), p, 4 * n) == 0, "different output");
                if (check)
                    cout << name << b << "," << m << "," << n << "," << f.side << "," << votes
                         << "," << active << ",0\n";
                else if (r >= 0)
                    cout << name << b << "," << r << "," << m << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
