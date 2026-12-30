#include "fixture.hpp"

struct Fixture : Field {
    using Field::Field;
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
