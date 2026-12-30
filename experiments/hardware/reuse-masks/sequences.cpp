#include "../shadow-reuse/inputs.hpp"
#include "../simd-fallback/counts.hpp"
#include <numeric>

constexpr U span = 8;
const vector<string> gpuMethods = {"full",   "native", "fused4", "wide",
                                   "branch", "hybrid", "fused8", "fusedHybrid"};
const vector<string> cpuMethods = {"row", "pop", "guard", "convert", "prepared"};
const vector<string> kernels = {"full",   "widePlane", "buildPlane", "fullPlane", "packBuild", "wide",
                                "branch", "hybrid",    "inspect",    "convert8",  "build8"};
struct Case {
    U tiles, k, seed;
    string shape;
};
vector<Case> cases() {
    vector<Case> v;
    for (U n : {2048u, N}) {
        for (U k : {0u, 32u})
            v.push_back({n, k, 714323, "block"});
        for (U k : {1u, 4u, 8u, 16u}) {
            for (string name : {"block", "even", "chunk", "random"})
                v.push_back({n, k, 714323, name});
            v.push_back({n, k, 908327, "random"});
        }
    }
    return v;
}

// Assign exactly N*k/32 hard receivers each batch. Locations are independent
// of both the height generator and the current receiver jitter.
void assignment(vector<U> &hard, const Case &s, mt19937 &perm) {
    fill(hard.begin(), hard.end(), 0u);
    if (s.shape == "even") {
        array<U, 32> lane;
        iota(lane.begin(), lane.end(), 0u);
        for (U i = 0; i < N; i += 32) {
            shuffle(lane.begin(), lane.end(), perm);
            for (U j = 0; j < s.k; j++)
                hard[i + lane[j]] = 1;
        }
    } else {
        U width = s.shape == "chunk" ? 8 : s.shape == "block" ? 32 : 1;
        vector<U> indices(N / width);
        iota(indices.begin(), indices.end(), 0u);
        shuffle(indices.begin(), indices.end(), perm);
        for (U j = 0; j < N * s.k / (32 * width); j++)
            fill_n(hard.begin() + width * indices[j], width, 1u);
    }
    test(accumulate(hard.begin(), hard.end(), 0u) == N * s.k / 32, "incorrect population");
}

struct Fixture {
    Data d;
    Case c;
    vector<Batch> frames;
    vector<int> truth, wide8, wide4, out;
    vector<U> needs;
    Fixture(Case spec, bool check) : d(Ramp, false, spec.tiles), c(spec), frames(span), out(N * span) {
        const U n = c.tiles;
        mt19937 gen(c.seed), perm(c.seed + 1113), noise(c.seed + 2027);
        if (check) {
            truth.resize(N * span);
            needs.resize(N * span);
            wide4.resize(n * 64);
        }
        wide8.resize(n * 64);
        vector<Receiver> planes(n);
        for (U i = 0; i < n; i++) {
            auto &v = planes[i];
            v = {24000 + int(gen() % 15000), int(gen() % 31) - 15, int(gen() % 31) - 15};
            for (U j = 0; j < 64; j++) {
                int e = int(gen() % 7) - 3;
                if (j == 0 || j == 7 || j == 56)
                    e = 0;
                if (j == 1)
                    e = -5;
                if (j == 2)
                    e = 5;
                int z = v.start + v.x * int(j % 8) + v.y * int(j / 8) + e;
                d.rowDepth[64 * i + j] = d.depth[addr(i, 64) + 32 * j] = z;
                wide8[(i & ~31u) * 64 + (i & 31u) * 8 + (j / 8) * 256 + j % 8] = z;
                if (check)
                    wide4[4 * (addr(i, 16) + 32 * (j / 4)) + j % 4] = z;
            }
        }
        vector<U> hard(N);
        for (U b = 0; b < span; b++) {
            assignment(hard, c, perm);
            auto &f = frames[b];
            for (U q = 0; q < N; q++) {
                U id = q & (n - 1);
                Receiver r = planes[id];
                int shift = (noise() & 1) ? 14 : -14;
                r.start += int(noise() % 5) - 2 + (hard[q] ? 0 : shift);
                f.rows[q] = r;
                if (check) {
                    int count = 0;
                    for (int j = 0; j < 64; j++) {
                        int64_t threshold = r.start + int64_t(j % 8) * r.x + int64_t(j / 8) * r.y;
                        count += d.rowDepth[64 * id + j] >= threshold;
                    }
                    truth[b * N + q] = count;
                    needs[b * N + q] = hard[q];
                    test((count > 0 && count < 64) == bool(hard[q]), "unexpected analytic mask");
                }
            }
            convert(f.rows, f.packet);
        }
    }
    void upload(Device &g) {
        U depth = 64 * c.tiles;
        g.start();
        g.upload(0, 0, d.depth.data(), depth);
        g.upload(5, 64 * N, wide8.data(), depth, 64 * N);
        for (U b = 0; b < span; b++)
            g.upload(1, (128 + 3 * b) * N, frames[b].packet.data(), 3 * N, 3 * N * b);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        g.submit();
    }
    void setup(Device &g, const string &entry) {
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(entry));
        vkCmdDispatch(g.cb, c.tiles / 128, 1, 1);
        g.sync();
    }
    double gpu(Device &g, U m, U count, bool check) {
        bool eight = m >= 3;
        bool conversion = m == 2 || m == 6 || m == 7;
        U offset = eight ? 64 * N : 0;
        g.start();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes * count, 0xffffffffu);
            vkCmdFillBuffer(g.cb, g.bufs[2].id, 0, 4 * g.bytes, 0xccccccccu);
            if (conversion)
                vkCmdFillBuffer(g.cb, g.bufs[5].id, offset * 4ull, 64ull * c.tiles * 4, 0xccccccccu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.bind(eight ? 1 : 0, c.tiles);
        g.beginTime();
        if (m == 1)
            setup(g, "buildPlane");
        if (m == 2)
            setup(g, "packBuild");
        if (m == 4 || m == 5 || m == 8)
            setup(g, "build8");
        if (m == 6 || m == 7)
            setup(g, "convert8");
        if (eight)
            g.bind(2, c.tiles);
        const char *names[] = {"full",   "fullPlane", "widePlane", "wide",   "branch",
                               "hybrid", "branch",    "hybrid",    "inspect"};
        for (U b = 0; b < count; b++)
            g.dispatch(names[m], b);
        g.endTime();
        if (check)
            g.readback(3, g.bytes * count);
        g.submit();
        if (check && m != 8) {
            test(!memcmp(g.ptr, truth.data(), g.bytes * count), "GPU count");
            if (conversion) {
                g.start();
                g.barrier(g.CS, g.TR, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                VkBufferCopy copy{4ull * offset, 0, 256ull * c.tiles};
                vkCmdCopyBuffer(g.cb, g.bufs[5].id, g.bufs[4].id, 1, &copy);
                g.barrier(g.TR, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_HOST_READ_BIT);
                g.submit();
                test(!memcmp(g.ptr, eight ? wide8.data() : wide4.data(), 256ull * c.tiles),
                     "converted taps");
            }
        }
        return g.elapsed();
    }
    void census(Device &g) {
        gpu(g, 8, span, true);
        auto *trace = static_cast<const U *>(g.ptr);
        for (U b = 0; b < span; b++) {
            U busy8 = 0, busy32 = 0, one = 0, few = 0, heavy = 0;
            for (U q = b * N; q < (b + 1) * N; q += 32) {
                U hits = accumulate(needs.begin() + q, needs.begin() + q + 32, 0u);
                busy32 += hits > 0;
                one += hits == 1;
                few += hits > 1 && hits <= 4;
                heavy += hits > 4;
                for (U j = 0; j < 32; j += 8)
                    busy8 += accumulate(needs.begin() + q + j, needs.begin() + q + j + 8, 0u) > 0;
                for (U j = 0; j < 32; j++)
                    test(trace[q + j] == (32 * 65536 + 256 * j + 2 * hits + needs[q + j]),
                         "wave trace");
            }
            cout << c.tiles << "," << c.seed << "," << c.shape << "," << c.k << "," << b << "," << busy8
                 << "," << busy32 << "," << one << "," << few << "," << heavy << "\n";
        }
    }

    double cpu(U m, U count, bool check) {
        if (check) {
            fill(out.begin(), out.end(), -1);
            fill(d.summary.begin(), d.summary.end(), -1);
        }
        auto start = chrono::steady_clock::now();
        if (m >= 2)
            buildRows(d);
        for (U b = 0; b < count; b++) {
            auto dst = out.data() + N * b;
            auto &f = frames[b];
            if (m <= 2) {
                d.rowInputs.swap(f.rows);
                if (m == 0)
                    rowKernel<true, false>(d, dst);
                else if (m == 1) {
                    for (U q = 0; q < N; q++)
                        dst[q] = pop32(&d.rowDepth[64 * (q & (c.tiles - 1))], d.rowInputs[q]);
                } else
                    rowKernel<true, true>(d, dst);
                d.rowInputs.swap(f.rows);
            } else {
                if (m == 3)
                    convert(f.rows, d.inputs);
                else
                    d.inputs.swap(f.packet);
                packetKernel<2, true>(d, dst);
                if (m == 4)
                    d.inputs.swap(f.packet);
            }
        }
        auto end = chrono::steady_clock::now();
        if (check)
            test(!memcmp(out.data(), truth.data(), 4ull * N * count), "CPU count");
        return chrono::duration<double, micro>(end - start).count();
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "use check, stats or run seed");
    string mode = argv[1];
    bool stats = mode == "stats", check = mode == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && mode == "run"), "arguments");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(span, kernels, 3, stats, {0, 64 * Device::bytes, 64 * Device::bytes});
    if (stats)
        return 0;
    // The subgroup test uses binding zero for output. All other buffers
    // keep their prior binding. The third view shares the eight-tap input.
    VkDescriptorBufferInfo output{g.bufs[3].id, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet desc{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    desc.dstSet = g.sets[2];
    desc.dstBinding = 0;
    desc.descriptorCount = 1;
    desc.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    desc.pBufferInfo = &output;
    vkUpdateDescriptorSets(g.dev, 1, &desc, 0, nullptr);
    cout << setprecision(12);
    if (check)
        cout << "tiles,seed,shape,per32,batch,busy8,busy32,one,few,heavy\n";
    else
        cout << "tiles,seed,shape,per32,device,batches,round,method,total_us\n";
    mt19937 rng(check ? 11 : stoul(argv[2]));
    auto order = cases();
    shuffle(order.begin(), order.end(), rng);
    for (const auto &spec : order) {
        Fixture x(spec, check);
        x.upload(g);
        if (check)
            x.census(g);
        // Never overlap a host timing and a device timing.
        bool swap = (rng() & 1u) != 0;
        for (bool gpu : {swap, !swap}) {
            const auto &methods = gpu ? gpuMethods : cpuMethods;
            vector<pair<U, U>> variants;
            for (U m = 0; m < methods.size(); m++)
                for (U b : {1, 2, 4, 8})
                    variants.push_back({m, b});
            for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
                shuffle(variants.begin(), variants.end(), rng);
                for (auto [m, b] : variants) {
                    double t = gpu ? x.gpu(g, m, b, check) : x.cpu(m, b, check);
                    if (!check && r >= 0)
                        cout << spec.tiles << "," << spec.seed << "," << spec.shape << "," << spec.k
                             << "," << (gpu ? "gpu" : "cpu") << "," << b << "," << r << ","
                             << methods[m] << "," << t << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &error) {
    cerr << error.what() << "\n";
    return 1;
}
