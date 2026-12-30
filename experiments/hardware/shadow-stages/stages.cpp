#include "../shadow-reuse/inputs.hpp"

// First compare complete sequences with just two timestamps. Run the
// diagnostic intervals and the redundant barrier controls separately.
const vector<string> kernels = {"full",      "wide",       "widePlane", "fullPlane",
                                "buildWide", "buildPlane", "packOnly",  "packBuild"};
const vector<string> scenes = {"scattered", "grouped", "rough"};
const vector<string> methods = {"full",          "wide",         "reuse",     "nativeProof",
                                "convertDirect", "convertProof", "fusedProof"};
const vector<string> modes = {"total", "stages", "extra"};

struct Plan {
    string name, first, second, query;
    bool original, packed, summary;
    Plan(string m) : name(m) {
        original = m != "wide" && m != "reuse";
        packed = m != "full" && m != "nativeProof";
        summary = m != "full" && m != "wide" && m != "convertDirect";
        if (m == "convertDirect" || m == "convertProof")
            first = "packOnly";
        if (m == "convertProof" || m == "reuse")
            second = "buildWide";
        if (m == "nativeProof")
            second = "buildPlane";
        if (m == "fusedProof")
            first = "packBuild";
        query = packed ? (summary ? "widePlane" : "wide") : (summary ? "fullPlane" : "full");
    }
    vector<VkDeviceSize> sizesFor(U n) const {
        auto t = Device::bytes;
        // A descriptor not read by this path still gets a small valid buffer.
        return {original ? 64 * t : 16, 3 * n * t, summary ? 4 * t : 16, n * t, 64 * t,
                packed ? 64 * t : 16};
    }
    vector<string> entries() const {
        vector<string> list{query};
        if (!first.empty())
            list.push_back(first);
        if (!second.empty())
            list.push_back(second);
        return list;
    }
};

struct Input : Sequence {
    vector<int> packed;
    Input(string name, bool verify)
        : Sequence(name == "rough" ? Rough : Ramp, name == "scattered", verify), packed(64 * N) {
        for (U i = 0; i < N; i++)
            for (U j = 0; j < 64; j++)
                packed[4 * (addr(i, 16) + 32 * (j / 4)) + j % 4] = d.rowDepth[i * 64 + j];
    }
    void upload(Device &g, U n, bool original = true, bool wide = true) {
        // Stage depth and receivers in separate submissions, reusing one
        // 32 MiB host allocation in the path-specific configurations.
        auto depth = [&](U index, const vector<int> &data) {
            g.start();
            g.upload(index, 0, data.data(), 64 * N);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            g.submit();
        };
        if (original)
            depth(0, d.depth);
        if (wide)
            depth(5, packed);
        g.start();
        for (U b = 0; b < n; b++)
            g.upload(1, 3 * b * N, batches[b].packet.data(), 3 * N, 3 * b * N);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
};

struct Times {
    double total, a, barrierA, b, barrierB, query;
};
struct Markers {
    Device &g;
    VkQueryPool pool;
    Markers(Device &device) : g(device) {
        VkQueryPoolCreateInfo cfg{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        cfg.queryType = VK_QUERY_TYPE_TIMESTAMP;
        cfg.queryCount = 6;
        ok(vkCreateQueryPool(g.dev, &cfg, nullptr, &pool));
    }
    ~Markers() { vkDestroyQueryPool(g.dev, pool, nullptr); }
    void at(U k) {
        if (!k)
            vkCmdResetQueryPool(g.cb, pool, 0, 6);
        vkCmdWriteTimestamp(
            g.cb, k ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool,
            k);
    }
    Times read() {
        uint64_t t[6];
        ok(vkGetQueryPoolResults(g.dev, pool, 0, 6, sizeof(t), t, 8,
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        auto interval = [&](int i, int j) {
            return double((t[j] - t[i]) & g.mask) * g.prop.limits.timestampPeriod / 1000.;
        };
        return {interval(0, 5), interval(0, 1), interval(1, 2),
                interval(2, 3), interval(3, 4), interval(4, 5)};
    }
};

Times run(Markers &clock, Input &input, const Plan &p, U n, U mode, bool verify) {
    Device &g = clock.g;
    bool split = mode == 1;
    g.start();
    g.bind();
    if (verify) {
        vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, n * g.bytes, 0xccccccccu);
        if (!p.first.empty())
            vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 64 * g.bytes, 0xbadbadbau);
        if (p.summary)
            vkCmdFillBuffer(g.cb, g.bufs[2].id, 0, 4 * g.bytes, 0xffffffffu);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (split)
        clock.at(0);
    else
        g.beginTime();
    if (!p.first.empty())
        g.dispatch(p.first);
    if (split)
        clock.at(1);
    if (!p.first.empty())
        g.sync();
    if (split)
        clock.at(2);
    if (!p.second.empty())
        g.dispatch(p.second);
    if (split)
        clock.at(3);
    if (!p.second.empty())
        g.sync();
    if (split)
        clock.at(4);
    // Retain all actual dependencies. This adds 16 redundant barriers to
    // measure marginal command cost, not the cost of a necessary dependency.
    if (mode == 2)
        for (int k = 0; k < 16; k++)
            g.sync();
    for (U j = 0; j < n; j++)
        g.dispatch(p.query, j);
    if (split)
        clock.at(5);
    else
        g.endTime();
    if (verify)
        g.readback(3, n * g.bytes);
    g.submit();
    if (verify) {
        test(!memcmp(g.ptr, input.truth.data(), n * g.bytes), "incorrect count");
        if (!p.first.empty()) {
            g.start();
            g.readback(5, 64 * g.bytes);
            g.submit();
            test(!memcmp(g.ptr, input.packed.data(), 64 * g.bytes), "incorrect conversion");
        }
    }
    if (split)
        return clock.read();
    return {g.elapsed(), 0, 0, 0, 0, 0};
}

void recordMemory(const string &path, U n, const Device &g) {
    const char *roles[] = {"original", "receivers", "summary", "results", "staging", "packed"};
    test(g.reservations.size() == 6, "missing allocations");
    for (U i = 0; i < 6; i++) {
        auto x = g.reservations[i];
        cout << path << "," << n << "," << roles[i] << "," << x.requested << "," << x.allocated << ","
             << x.type << "," << x.heap << "," << x.flags << "\n";
    }
}
void footprint() {
    cout << "path,batches,role,requested,allocated,type,heap,flags\n";
    Input data("scattered", true);
    for (U n : {1, 4, 8, 16}) {
        for (auto &m : methods) {
            Plan p(m);
            Device g(n, p.entries(), 1, false, {}, false, p.sizesFor(n));
            Markers marks(g);
            data.upload(g, n, p.original, !p.original);
            run(marks, data, p, n, 0, true);
            recordMemory(m, n, g);
        }
    }
    Device g(maxBatches, kernels);
    Markers marks(g);
    data.upload(g, maxBatches);
    for (auto &m : methods)
        run(marks, data, Plan(m), maxBatches, 0, true);
    recordMemory("shared", maxBatches, g);
}

struct Trial {
    U method, n, mode;
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "use check, memory, stats or run seed");
    string task = argv[1];
    if (task == "memory") {
        footprint();
        return 0;
    }
    bool stats = task == "stats", check = task == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && task == "run"), "mode");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(maxBatches, kernels, 1, stats);
    if (stats)
        return 0;
    Markers clock(g);
    mt19937 rng(check ? 0 : stoul(argv[2]));
    auto order = scenes;
    shuffle(order.begin(), order.end(), rng);
    cout << setprecision(12);
    if (check)
        cout << "scene,uniform,configurations,answers,conversions\n";
    else
        cout << "scene,batches,round,method,mode,total_us,first_us,gap1_us,second_us,gap2_us,queries_"
                "us\n";
    for (auto &name : order) {
        Input data(name, check);
        data.upload(g, maxBatches);
        vector<Trial> trials;
        for (U m = 0; m < methods.size(); m++) {
            for (U n = 1; n <= 8; n++)
                trials.push_back({m, n, 0});
            trials.push_back({m, 16, 0});
            for (U n : {4, 8}) {
                trials.push_back({m, n, 1});
                trials.push_back({m, n, 2});
            }
        }
        uint64_t answers = 0, conversions = 0;
        for (int r = check ? 0 : -2; r < (check ? 1 : 7); r++) {
            shuffle(trials.begin(), trials.end(), rng);
            for (auto v : trials) {
                Plan p(methods[v.method]);
                auto t = run(clock, data, p, v.n, v.mode, check);
                if (check) {
                    answers += uint64_t(v.n) * N;
                    if (!p.first.empty())
                        ++conversions;
                } else if (r >= 0)
                    cout << name << "," << v.n << "," << r << "," << p.name << "," << modes[v.mode]
                         << "," << t.total << "," << t.a << "," << t.barrierA << "," << t.b << ","
                         << t.barrierB << "," << t.query << "\n";
            }
        }
        if (check) {
            U uniform = U(count_if(data.truth.begin(), data.truth.end(),
                                   [](int n) { return n == 0 || n == 64; }));
            cout << name << "," << uniform << "," << trials.size() << "," << answers << ","
                 << conversions << "\n";
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
