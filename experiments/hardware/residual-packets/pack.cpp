#include "../shadow-reuse/device.hpp"
#include <numeric>
struct Layout {
    U bits, chunk, block, pad, shift;
};
struct Shader {
    string name;
    U view;
};
struct Path {
    string name;
    U tiles, hard, seed;
};
const vector<Path> paths{
    {"thin", N, 4, 71171},   {"half", N, 16, 97381},   {"groups", N, 16, 97381},
    {"all", N, 32, 71171},   {"repeat", N, 16, 61757}, {"small", 2048, 16, 61757},
    {"edges", N, 16, 31103}, {"bytes", N, 16, 31103},  {"wide", N, 16, 31103}};

struct Fixture {
    Path cfg;
    vector<int> inputs, summary;
    vector<U> expected, raw, hard;
    U above4 = 0, above8 = 0;
    explicit Fixture(Path s)
        : cfg(s), inputs(3 * N), summary(4 * s.tiles), expected(N), raw(64 * s.tiles), hard(N) {
        mt19937 rng(s.seed), locations(s.seed + 909);
        U n = s.tiles;
        vector<U> ids(n);
        iota(ids.begin(), ids.end(), 0u);
        if (s.name == "groups") {
            vector<U> order(n / 32);
            iota(order.begin(), order.end(), 0u);
            shuffle(order.begin(), order.end(), locations);
            for (U i = 0; i < n; i++)
                ids[i] = 32 * order[i / 32] + (i % 32);
        } else
            shuffle(ids.begin(), ids.end(), locations);
        for (U i = 0; i < n; i++) {
            U id = ids[i];
            bool mixed = i < n * s.hard / 32;
            int base = 18000 + int(rng() % 29000), dx = int(rng() % 31) - 15,
                dy = int(rng() % 31) - 15;
            int offset = mixed ? 0 : (rng() & 1 ? 23 : -23);
            int spread = 10;
            if (mixed && s.name == "edges")
                spread = i % 16 == 0 ? 256 : (i % 16 == 1 ? 16 : 15);
            if (mixed && s.name == "bytes")
                spread = i % 2 ? 16 : 255;
            if (mixed && s.name == "wide")
                spread = i % 2 ? 256 : 65535;
            U *d = raw.data() + 64 * id;
            for (int j = 0; j < 64; j++) {
                int eta = int(rng() % 7) - 3;
                if (j == 0 || j == 7 || j == 56)
                    eta = 0;
                if (j == 21)
                    eta = -(spread / 2);
                if (j == 33)
                    eta = spread - spread / 2;
                int z = base + offset + dx * (j % 8) + dy * (j / 8) + eta;
                if (spread == 65535 && (j == 21 || j == 33))
                    z = j == 21 ? 0 : 65535;
                test(z >= 0 && z <= 65535, "unsigned depth");
                d[j] = U(z);
            }
            int ax = (int(d[7]) - int(d[0])) / 7, ay = (int(d[56]) - int(d[0])) / 7;
            int lo = INT_MAX, hi = INT_MIN;
            for (int j = 0; j < 64; j++) {
                int z = int(d[j]) - ax * (j % 8) - ay * (j / 8);
                lo = min(lo, z);
                hi = max(hi, z);
            }
            test(spread == 65535 ? hi - lo >= 256 : hi - lo == spread, "range boundary");
            U a = addr(id, 4);
            summary[a] = lo;
            summary[a + 32] = hi;
            summary[a + 64] = ax;
            summary[a + 96] = ay;
            for (U q = id; q < N; q += n) {
                U k = addr(q, 3);
                int start = base + int((q / n) % 7) - 3;
                // Receiver slopes can differ from the fitted slopes.
                int rx = dx + int(rng() % 3) - 1, ry = dy + int(rng() % 3) - 1;
                inputs[k] = start;
                inputs[k + 32] = rx;
                inputs[k + 64] = ry;
                U hits = 0;
                for (int j = 0; j < 64; j++)
                    hits += int64_t(d[j]) >=
                            int64_t(start) + int64_t(rx) * (j % 8) + int64_t(ry) * (j / 8);
                expected[q] = hits;
                int low = start - lo + 7 * (min(0, rx - ax) + min(0, ry - ay));
                int high = start - lo + 7 * (max(0, rx - ax) + max(0, ry - ay));
                bool unresolved = high > 0 && low <= hi - lo;
                test(unresolved == mixed, "proof fraction");
                test(unresolved || (high <= 0 ? hits == 64 : hits == 0),
                     "incorrect classification");
                hard[q] = unresolved;
                above4 += unresolved && hi - lo > 15;
                above8 += unresolved && hi - lo > 255;
            }
        }
    }
    vector<U> encode(Layout v) {
        U groups = cfg.tiles / v.block, parts = 64 / v.chunk, words = v.bits * v.chunk / 32;
        U stride = words * v.block + 4 * v.pad;
        vector<U> data(groups * parts * stride, 0);
        test(data.size() <= 64 * N, "descriptor size");
        for (U tile = 0; tile < cfg.tiles; tile++) {
            U a = addr(tile, 4);
            int lo = summary[a], hi = summary[a + 32], sx = summary[a + 64], sy = summary[a + 96];
            if (v.bits < 16 && hi - lo >= (1 << v.bits))
                continue;
            U k = (tile / v.block) * parts * stride + (tile % v.block) * words;
            for (U j = 0; j < 64; j++) {
                U rawValue = raw[64 * tile + j];
                int plane = lo + sx * int(j % 8) + sy * int(j / 8);
                U value = v.bits >= 16 ? rawValue : U(int(rawValue) - plane);
                U bit = v.bits * (j % v.chunk);
                U index = k + (j / v.chunk) * stride + bit / 32;
                test(index < data.size() && (v.bits == 32 || value < (1u << v.bits)), "packing");
                data[index] |= value << (bit % 32);
                U decoded = data[index] >> (bit % 32);
                test((v.bits >= 16 ? int(decoded) : int(decoded) + plane) == int(rawValue),
                     "round trip");
            }
        }
        return data;
    }
    void upload(Device &g, const vector<Layout> &views, const vector<VkDeviceSize> &offsets) {
        vector<U> copy = encode({16, 16, 1, 0, 0});
        g.start();
        g.upload(0, 0, copy.data(), U(copy.size()));
        g.upload(1, 32 * N, inputs.data(), 3 * N);
        g.upload(2, 35 * N, summary.data(), 4 * cfg.tiles);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
        for (U i = 0; i < views.size(); i++) {
            auto data = encode(views[i]);
            g.start();
            g.upload(5, 0, data.data(), U(data.size()), U(offsets[i] / 4));
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            g.submit();
        }
    }
    double run(Device &g, const Shader &s, bool check) {
        g.start();
        g.bind(s.view, cfg.tiles);
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, Device::bytes, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(s.name));
        vkCmdDispatch(g.cb, N / 128, 1, 1);
        g.endTime();
        g.readback(3, Device::bytes);
        g.submit();
        if (s.name != "audit" && memcmp(g.ptr, expected.data(), Device::bytes))
            throw runtime_error("coverage error in " + s.name + " for " + cfg.name);
        return g.elapsed();
    }
    void audit(Device &g) {
        run(g, {"audit", 0}, true);
        auto ptr = static_cast<const U *>(g.ptr);
        U width = ptr[0] >> 24;
        test(width > 0 && width <= 128 && N % width == 0, "subgroup size");
        U empty = 0, partial = 0, full = 0, escapes = 0, cross = 0;
        for (U first = 0; first < N; first += width) {
            U active = 0, wide = 0;
            for (U q = first; q < first + width; q++) {
                U a = addr(q % cfg.tiles, 4);
                active += hard[q];
                wide += hard[q] && summary[a + 32] - summary[a] > 15;
            }
            for (U q = first; q < first + width; q++)
                test(ptr[q] == ((width << 24) | (wide << 16) | (active << 8) | hard[q]),
                     "lane diagnostic");
            empty += active == 0;
            partial += active > 0 && active < width;
            full += active == width;
            escapes += wide > 0;
            cross += wide > 0 && wide < active;
        }
        cout << cfg.name << "," << cfg.seed << "," << cfg.tiles << "," << N * cfg.hard / 32 << ","
             << above4 << "," << above8 << "," << width << "," << empty << "," << partial << ","
             << full << "," << escapes << "," << cross << ","
             << accumulate(expected.begin(), expected.end(), 0ull) << "\n";
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run launch");
    string task = argv[1];
    bool warm = task == "sustained";
    if (warm)
        task = "run";
    bool check = task == "check", stats = task == "stats";
    test(((check || stats) && argc == 2) || (task == "run" && argc == 3), "arguments");
    U launch = argc == 3 ? stoul(argv[2]) : 0;
    test(launch <= 5 && (!launch || task == "run"), "launch");
    ifstream plan("plan.txt");
    vector<Layout> layouts;
    vector<Shader> menu;
    vector<string> names = {"audit"};
    U count;
    test(bool(plan >> count) && count >= 1 && count <= 16, "layouts");
    for (U i = 0; i < count; i++) {
        Layout a{};
        test(bool(plan >> a.bits >> a.chunk >> a.block >> a.pad >> a.shift), "layout");
        test(a.bits >= 4 && a.bits <= 32 && !(a.bits & (a.bits - 1)) && a.chunk >= 8 &&
                 a.chunk <= 64 && !(a.chunk & (a.chunk - 1)) && (a.bits * a.chunk) % 128 == 0 &&
                 a.block && a.block <= 128 && !(a.block & (a.block - 1)) && a.pad <= 2 &&
                 a.shift <= 32 && !(a.shift % 16),
             "layout domain");
        layouts.push_back(a);
    }
    Shader s;
    while (plan >> s.name >> s.view) {
        test(s.view < count, "view");
        names.push_back(s.name);
        menu.push_back(s);
    }
    test(menu.size() && plan.eof(), "plan");
    vector<VkDeviceSize> offsets;
    for (U i = 0; i < count; i++)
        offsets.push_back(((i + launch) % count) * (64 * Device::bytes + 256) + layouts[i].shift);
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, names, count, stats, offsets);
    if (stats)
        return 0;
    if (check)
        cout << "scene,seed,tiles,hard,over4,over8,width,empty,partial,full,wide_groups,mixed_"
                "groups,sum\n";
    else
        cout << "scene,round,method,us\n";
    mt19937 rng(531641 + launch);
    auto order = paths;
    shuffle(order.begin(), order.end(), rng);
    for (auto path : order) {
        Fixture fixture(path);
        fixture.upload(g, layouts, offsets);
        // Optional conditioning only. Short submissions keep the queue responsive.
        // The checked run exercises one submission before validation.
        if (warm || check) {
            for (int i = 0; i < (warm ? 32 : 1); ++i) {
                g.start();
                g.bind(0, path.tiles);
                vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at("direct32"));
                for (int j = 0; j < 32; ++j) {
                    vkCmdDispatch(g.cb, N / 128, 1, 1);
                    g.sync();
                }
                g.submit();
            }
        }
        if (check) {
            fixture.audit(g);
            for (auto &m : menu)
                fixture.run(g, m, true);
        } else
            for (int r = -2; r < 7; r++) {
                shuffle(menu.begin(), menu.end(), rng);
                for (auto &m : menu) {
                    double us = fixture.run(g, m, false);
                    if (r >= 0)
                        cout << path.name << "," << r << "," << m.name << "," << setprecision(10)
                             << us << "\n";
                }
            }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
