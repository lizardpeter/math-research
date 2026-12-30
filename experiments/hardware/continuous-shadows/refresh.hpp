// Included by study.cpp for the temporal follow-up. Restore a previous
// summary before every trial, then time only the changed rectangle and query.
using Plane = vector<float>;
struct History {
    Plane fine, coarse;
};
const vector<string> patterns{"contact", "bands", "broad", "rough"};
const vector<string> refreshMethods{"full", "reuse", "one", "two", "four"};

void rebuild(Atlas &a, U tile, U dirty) {
    if (!dirty)
        return;
    U width = dirty > 1 ? 2 * tile : tile;
    U height = dirty == 4 ? 2 * tile : tile;
    for (auto name : {"reduce32", "reduce128"}) {
        U scale = string(name) == "reduce32" ? 32 : 512;
        test(width % scale == 0 && height % scale == 0, "alignment");
        vkCmdBindPipeline(a.cb, VK_PIPELINE_BIND_POINT_COMPUTE, a.pipelines.at(name));
        vkCmdDispatch(a.cb, width / scale, height / scale, 1);
        a.sync();
    }
}

// Read only the active columns when checking a snapshot. Unused atlas space
// is never addressed by a valid receiver.
History capture(Atlas &a, U active) {
    History h;
    for (U scale : {32, 128}) {
        U stride = Atlas::width / scale;
        U rows = active / scale;
        a.start();
        a.readback(scale == 32 ? 1 : 2, 8 * rows * stride);
        a.submit();
        auto p = static_cast<const float *>(a.ptr);
        auto &v = scale == 32 ? h.fine : h.coarse;
        v.resize(2 * rows * stride);
        for (U j = 0; j < rows; j++)
            copy_n(p + 2 * j * stride, 2 * rows, v.data() + 2 * j * stride);
    }
    return h;
}

void restore(Atlas &a, const History &h) {
    a.start();
    a.upload(1, 0, h.fine.data(), U(h.fine.size()));
    a.upload(2, U(h.fine.size()), h.coarse.data(), U(h.coarse.size()));
    a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    a.submit();
}

double updated(Atlas &a, U n, U tile, U dirty, bool baseline) {
    a.start();
    a.bindAll();
    a.beginTime();
    rebuild(a, tile, dirty);
    a.runShader(baseline ? "full" : "hybrid", n);
    a.endTime();
    a.readback(3, 4 * n);
    a.submit();
    return a.elapsed();
}

int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run");
    string cmd = argv[1];
    bool stats = cmd == "stats", check = cmd == "check";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a({"reduce32", "reduce128", "full", "hybrid"}, stats);
    if (stats)
        return 0;
    test(check || (cmd == "run" && argc == 3), "command");
    cout << setprecision(12);
    cout << (check ? "case,method,count,changed,wrong,stale,stale_peak\n"
                   : "case,round,method,us\n");
    mt19937 rng(check ? 0 : 8819 + stoul(argv[2]));
    auto order = patterns;
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    for (auto scene : order) {
        Fixture f(scene);
        test(f.tile == 1024, "shape");
        map<U, History> states;
        // All invalidated tiles were clear in the previous frame. Current
        // atlas contents and receiver queries are identical for every method.
        for (U d : {1, 2, 4, 0}) {
            auto current = f.depth;
            if (d)
                for (int y = 0; y < (d == 4 ? f.side : f.tile); y++)
                    fill_n(f.depth.data() + Atlas::width * y, d == 1 ? f.tile : f.side, 1.f);
            f.stage(a);
            prepareCache(a, f.side);
            states[d] = capture(a, f.side);
            f.depth.swap(current);
        }
        updated(a, Atlas::total, f.tile, 0, true);
        auto pointer = static_cast<const float *>(a.ptr);
        Plane ref(pointer, pointer + Atlas::total);
        for (float x : ref)
            test(x >= 0 && x <= 1, "bad reference");
        const U changes[] = {0, 0, 1, 2, 4};
        using Job = pair<U, U>;
        vector<Job> jobs;
        for (U b : {1, 2, 4, 8})
            for (U k = 0; k < refreshMethods.size(); k++)
                jobs.emplace_back(b, k);
        for (int round = check ? 0 : -2; round < (check ? 1 : 5); round++) {
            if (!check)
                shuffle(jobs.begin(), jobs.end(), rng);
            for (auto [b, k] : jobs) {
                U n = b * N, d = changes[k], stale = 0;
                double peak = 0;
                restore(a, states.at(d));
                if (check && d) {
                    updated(a, n, f.tile, 0, false);
                    for (U i = 0; i < n; i++) {
                        float r = pointer[i];
                        test(r >= 0 && r <= 1, "bad stale result");
                        stale += r != ref[i];
                        peak = max(peak, abs(double(r) - ref[i]));
                    }
                }
                double us = updated(a, n, f.tile, d, k == 0);
                test(memcmp(ref.data(), pointer, 4 * n) == 0, "refresh visibility mismatch");
                if (check) {
                    auto after = capture(a, f.side);
                    test(after.fine == states.at(0).fine && after.coarse == states.at(0).coarse,
                         "refresh range mismatch");
                    cout << scene << b << "," << refreshMethods[k] << "," << n << "," << d << ",0,"
                         << stale << "," << peak << "\n";
                } else if (round >= 0)
                    cout << scene << b << "," << round << "," << refreshMethods[k] << "," << us
                         << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
