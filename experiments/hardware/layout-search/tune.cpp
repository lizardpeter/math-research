#include "../shadow-reuse/device.hpp"
#include <numeric>

struct Variant {
    string name;
    U view, group;
};

struct Trial {
    string name;
    U tiles, hard, seed;
};
const vector<Trial> train = {
    {"grouped", N, 4, 72031}, {"scattered", N, 4, 72031}, {"rough", N, 32, 72031}};
const vector<Trial> held = {{"thin", N, 1, 12191},         {"random", N, 4, 42271},
                            {"cluster", N, 4, 42271},      {"dense", N, 16, 92319},
                            {"denseBlocks", N, 16, 92319}, {"all", N, 32, 46523},
                            {"small", 2048, 4, 54291},     {"smallDense", 2048, 16, 75122}};

struct Fixture {
    Trial spec;
    vector<int> rows, inputs, summary, answers;
    vector<U> hard;
    Fixture(Trial s) : spec(s), hard(N) {
        if (s.seed == 72031) {
            Data d(s.name == "rough" ? Rough : Ramp, s.name == "scattered", s.tiles);
            auto c = checkProof(d);
            test(c.decided == N - N * s.hard / 32, "Unexpected training coverage");
            for (U q = 0; q < N; ++q)
                hard[q] = proof(d, q, true) < 0;
            rows.swap(d.rowDepth);
            inputs.swap(d.inputs);
            summary.swap(d.summary);
            answers.swap(d.answer);
        } else
            generate();
    }
    void generate() {
        U n = spec.tiles;
        rows.resize(n * 64);
        inputs.resize(N * 3);
        summary.resize(n * 4);
        answers.resize(N);
        vector<U> order(n);
        iota(order.begin(), order.end(), 0u);
        mt19937 permute(spec.seed + 17), rng(spec.seed);
        // Each pair of layouts uses the same logical values and only permutes their slots.
        if (spec.name == "cluster") {
            vector<U> groups(n / 32);
            iota(groups.begin(), groups.end(), 0u);
            shuffle(groups.begin(), groups.end(), permute);
            for (U a = 0; a < n / 32; ++a) {
                U offset = (permute() % 8) * 4;
                for (U b = 0; b < 8; ++b)
                    for (U j = 0; j < 4; ++j)
                        order[b * (n / 8) + a * 4 + j] = groups[a] * 32 + (offset + b * 4) % 32 + j;
            }
        } else if (spec.name == "denseBlocks") {
            vector<U> groups(n / 32);
            iota(groups.begin(), groups.end(), 0u);
            shuffle(groups.begin(), groups.end(), permute);
            for (U i = 0; i < n; ++i)
                order[i] = 32 * groups[i / 32] + (i & 31u);
        } else
            shuffle(order.begin(), order.end(), permute);
        vector<U> used(n);
        for (U i = 0; i < n; ++i) {
            U id = order[i];
            test(id < n && !used[id]++, "Invalid permutation");
            bool mixed = i < n * spec.hard / 32;
            int start = 20000 + int(rng() % 24000), dx = int(rng() % 31) - 15, dy = int(rng() % 31) - 15;
            int off = mixed ? 0 : ((rng() & 1) ? 15 : -15);
            int *p = rows.data() + 64 * id;
            for (int k = 0; k < 64; ++k) {
                int eps = int(rng() % 7) - 3;
                if (k == 0 || k == 7 || k == 56)
                    eps = 0;
                if (mixed && k == 21)
                    eps = -5;
                if (mixed && k == 33)
                    eps = 5;
                p[k] = start + off + (k % 8) * dx + (k / 8) * dy + eps;
            }
            int sx = p[7] - p[0], sy = p[56] - p[0];
            int64_t lo = INT64_MAX, hi = INT64_MIN;
            for (int k = 0; k < 64; ++k) {
                int64_t v = 7LL * p[k] - sx * (k % 8) - sy * (k / 8);
                lo = min(lo, v);
                hi = max(hi, v);
            }
            U a = addr(id, 4);
            summary[a] = int(lo);
            summary[a + 32] = int(hi);
            summary[a + 64] = sx;
            summary[a + 96] = sy;
            for (U q = id; q < N; q += n) {
                int bias = start + int((q / n) % 7) - 3;
                U b = addr(q, 3);
                inputs[b] = bias;
                inputs[b + 32] = dx;
                inputs[b + 64] = dy;
                int total = 0;
                for (int y = 0; y < 8; ++y)
                    for (int x = 0; x < 8; ++x)
                        total +=
                            int64_t(p[8 * y + x]) >= int64_t(bias) + x * int64_t(dx) + y * int64_t(dy);
                test(mixed == (total > 0 && total < 64), "Bad coverage");
                answers[q] = total;
                hard[q] = mixed;
            }
        }
    }
    void pack(vector<int> &data, U w) const {
        for (U q = 0; q < spec.tiles; ++q)
            for (U j = 0; j < 64; ++j)
                data[w * (addr(q, 64 / w) + 32 * (j / w)) + j % w] = rows[64 * q + j];
    }
    void upload(Device &g) {
        U n = spec.tiles;
        vector<int> data(64 * n);
        for (U v = 0; v < 4; v++) {
            pack(data, 1u << v);
            g.start();
            g.upload(5, 0, data.data(), 64 * n, v * 64 * N);
            if (!v)
                g.upload(0, 64 * N, data.data(), 64 * n);
            if (v == 1) {
                g.upload(1, 64 * N, inputs.data(), 3 * N);
                g.upload(2, 67 * N, summary.data(), 4 * n);
            }
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            g.submit();
        }
    }
    double run(Device &g, const Variant &m, bool verify) {
        g.start();
        g.bind(m.view, spec.tiles);
        if (verify) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(m.name));
        vkCmdDispatch(g.cb, N / m.group, 1, 1);
        g.endTime();
        if (verify)
            g.readback(3, g.bytes);
        g.submit();
        if (verify && m.name != "census" && memcmp(g.ptr, answers.data(), g.bytes))
            throw runtime_error("Result mismatch for " + spec.name + " " + m.name);
        return g.elapsed();
    }
    void audit(Device &g) {
        run(g, {"census", 0, 128}, true);
        auto p = static_cast<const U *>(g.ptr);
        U width = p[0] >> 16;
        U unresolved = 0, empty = 0, mixed = 0, full = 0;
        for (U q = 0; q < N; ++q) {
            U active = (p[q] & 65535u) / 2;
            test(width > 0 && width == (p[q] >> 16) && active <= width && (p[q] & 1) == hard[q],
                 "Subgroup verification failed");
            unresolved += hard[q];
            empty += active == 0;
            full += active == width;
            mixed += active > 0 && active < width;
        }
        test(unresolved == N * spec.hard / 32 && empty + mixed + full == N, "Invalid audit counts");
        cout << spec.name << "," << spec.tiles << "," << spec.seed << "," << unresolved << "," << width
             << "," << empty << "," << mixed << "," << full << "\n";
    }
};

// Offset-only diagnostic. For each width the same pipeline and logical
// data are used with three distinct base addresses. Rotate the slots
// between launches so no particular method always receives the first one.
void alignment(int rounds, U seed) {
    test(rounds >= 0, "Bad alignment rounds");
    vector<VkDeviceSize> offsets;
    vector<Variant> variants;
    for (U i = 0; i < 6; i++) {
        U slot = (seed + i) % 6;
        offsets.push_back(slot * (Device::bytes * 64 + 256) + 16 * (i % 3));
        variants.push_back({i < 3 ? "w4l4r2a1g128" : "w8l4r2a1g128", i, 128});
    }
    Device g(1, {"w4l4r2a1g128", "w8l4r2a1g128"}, 6, false, offsets);
    cout << setprecision(10) << "scene,round,width,offset_bytes,distinct_32B_sectors,us\n";
    mt19937 rng(19227 + seed);
    auto cases = train;
    cases.insert(cases.end(), held.begin(), held.end());
    shuffle(cases.begin(), cases.end(), rng);
    for (auto s : cases) {
        Fixture f(s);
        U n = s.tiles;
        vector<int> data(64 * n);
        array<U, 6> counts{};
        for (U i = 0; i < 6; i++) {
            U w = i < 3 ? 4 : 8, delta = 4 * (i % 3);
            if (i % 3 == 0)
                f.pack(data, w);
            g.start();
            g.upload(5, 0, data.data(), 64 * n, U(offsets[i] / 4));
            if (i == 0) {
                g.upload(1, 64 * N, f.inputs.data(), 3 * N);
                g.upload(2, 67 * N, f.summary.data(), 4 * n);
            }
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            g.submit();
            // Model the union of depth sectors across the whole sweep, counting
            // a repeated tile once. Enumerate logical addresses outside timing.
            vector<uint8_t> touched(8 * n + 1);
            for (U id = 0; id < n; id++)
                if (f.hard[id]) {
                    for (U j = 0; j < 64; j += 4) {
                        U sector = (delta + w * (addr(id, 64 / w) + 32 * (j / w)) + j % w) / 8;
                        touched[sector] = 1;
                    }
                }
            counts[i] = accumulate(touched.begin(), touched.end(), 0u);
        }
        for (int r = -3; r < rounds; r++) {
            shuffle(variants.begin(), variants.end(), rng);
            for (auto &m : variants) {
                U i = m.view;
                double time = f.run(g, m, r == -3);
                if (r >= 0)
                    cout << s.name << "," << r << "," << (i < 3 ? 4 : 8) << "," << 16 * (i % 3) << ","
                         << counts[i] << "," << time << "\n";
            }
        }
    }
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 4, "Use stats, check, train rounds seed or held rounds seed");
    string mode = argv[1];
    if (mode == "alignment" && argc == 4) {
        alignment(stoi(argv[2]), stoul(argv[3]));
        return 0;
    }
    bool check = mode == "check", stats = mode == "stats";
    test(((check || stats) && argc == 2) || ((mode == "train" || mode == "held") && argc == 4),
         "Invalid mode");
    int rounds = argc == 4 ? stoi(argv[2]) : 0;
    test(check || stats || rounds > 0, "Bad rounds");
    vector<string> files = {"census"};
    vector<Variant> variants;
    ifstream manifest("plan.txt");
    Variant v;
    while (manifest >> v.name >> v.view >> v.group) {
        test(v.view < 4 && (v.group == 64 || v.group == 128 || v.group == 256), "Invalid variant");
        files.push_back(v.name);
        variants.push_back(v);
    }
    test(variants.size() > 0 && manifest.eof(), "Invalid plan");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, files, 4, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,tiles,seed,unresolved,subgroup_size,empty_lanes,mixed_lanes,full_lanes\n";
    else
        cout << setprecision(10) << "scene,round,shader,us\n";
    vector<Trial> cases = mode == "held" ? held : train;
    if (check)
        cases.insert(cases.end(), held.begin(), held.end());
    mt19937 rng(check ? 0 : stoul(argv[3]));
    if (!check)
        shuffle(cases.begin(), cases.end(), rng);
    for (auto &s : cases) {
        Fixture f(s);
        f.upload(g);
        if (check) {
            f.audit(g);
            for (auto &m : variants)
                f.run(g, m, true);
        } else {
            for (int r = -3; r < rounds; ++r) {
                shuffle(variants.begin(), variants.end(), rng);
                for (auto &m : variants) {
                    double us = f.run(g, m, false);
                    if (r >= 0)
                        cout << s.name << "," << r << "," << m.name << "," << us << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
