#include "../paired-bounds/tiles.hpp"

const vector<string> scenes = {"stable",    "jump",  "preview", "late",
                               "alternate", "drift", "patches", "rough"};
const vector<string> methods = {"direct", "five",    "choose",    "separate",
                                "fused",  "refresh", "threshold", "uniform"};
const vector<U> sizes = {1, 2, 4, 8};

struct Run : Tiles {
    Run(string name, bool check)
        : Tiles(name == "rough" || name == "patches" ? name : "badOrigin", false, 783617) {
        scene = name;
        mt19937 gen(7801);
        for (U q = 0; q < N * batches; q++) {
            U r = addr(q, 3), b = q / N;
            if (name == "preview" && b == 1) {
                int sign = original[(q % N) * 64] > receiver[r] ? 1 : -1;
                receiver[r] += 11 * sign;
            }
            if (((name == "jump" || name == "preview") && b == 0) || (name == "late" && b < 3) ||
                (name == "alternate" && b % 2)) {
                receiver[r + 32] += 5;
                receiver[r + 64] -= 4;
            }
            if (name == "drift") {
                receiver[r + 32] += int(gen() % 3) - 1;
                receiver[r + 64] += int(gen() % 3) - 1;
            }
        }
        if (check)
            reference();
    }

    void auditRun(Device &g, U m, const int *out) {
        vector<int> expected(4 * N);
        array<U, batches> solved = {}, writes = {}, mixed = {};
        for (U i = 0; i < N; i++) {
            int64_t lo = 0, hi = 0;
            int dx = 0, dy = 0;
            for (U b = 0; b < batches; b++) {
                U q = i + b * N, r = addr(q, 3);
                int x = receiver[r + 32], y = receiver[r + 64];
                int64_t mx = dx - x, my = dy - y;
                int64_t small = lo - receiver[r] + 7 * (min(0LL, mx) + min(0LL, my));
                int64_t big = hi - receiver[r] + 7 * (max(0LL, mx) + max(0LL, my));
                bool known = b && (small >= 0 || big < 0);
                if (known)
                    test(truth[q] == (small >= 0 ? 64 : 0), "unsound decision");
                int change = max(abs(dx - x), abs(dy - y));
                bool update =
                    !b || (!known && ((m == 5 && change > 0) || (m == 6 && change >= 3) ||
                                      (m == 7 && change > 0 && (truth[q] == 0 || truth[q] == 64))));
                solved[b] += known;
                writes[b] += update;
                mixed[b] += truth[q] != 0 && truth[q] != 64;
                test(out[q] == truth[q] + (!known ? 128 : 0) + (update ? 256 : 0),
                     "wrong trace or count");
                if (update) {
                    dx = x;
                    dy = y;
                    lo = INT64_MAX;
                    hi = INT64_MIN;
                    for (int j = 0; j < 64; j++) {
                        int64_t v =
                            original[i * 64 + j] - int64_t(dx) * (j % 8) - int64_t(dy) * (j / 8);
                        lo = min(lo, v);
                        hi = max(hi, v);
                    }
                }
            }
            U k = addr(i, 4);
            expected[k] = int(lo);
            expected[k + 32] = int(hi);
            expected[k + 64] = dx;
            expected[k + 96] = dy;
        }
        g.start();
        g.readback(5, 4 * g.bytes);
        g.submit();
        test(!memcmp(g.ptr, expected.data(), 4 * g.bytes), "wrong state");
        for (U b = 0; b < batches; b++)
            cout << scene << "," << methods[m] << "," << b << "," << solved[b] << "," << writes[b]
                 << "," << mixed[b] << "\n";
    }

    double run(Device &g, U m, U count, bool check, bool audit = false) {
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes * count, 0xbadbadbau);
            vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 4 * g.bytes, 0xcacacacau);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        g.beginTime();
        if (!m) {
            for (U i = 0; i < count; i++)
                g.dispatch("direct", i);
        } else if (m <= 3) {
            g.dispatch(methods[m]);
            g.sync();
            for (U i = 0; i < count; i++)
                g.dispatch("query", i);
        } else {
            g.dispatch(audit ? "startCheck" : "start");
            for (U i = 1; i < count; i++) {
                if (i == 1 || m >= 5)
                    g.sync();
                g.dispatch(methods[m] + (audit ? "Check" : ""), i);
            }
        }
        g.endTime();
        if (check)
            g.readback(3, count * g.bytes);
        g.submit();
        double us = g.elapsed();
        if (audit)
            auditRun(g, m, static_cast<const int *>(g.ptr));
        else if (check && memcmp(g.ptr, truth.data(), count * g.bytes))
            throw runtime_error("answer mismatch " + scene + " " + methods[m]);
        return us;
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run seed");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    test((argc == 2 && (check || stats)) || (argc == 3 && task == "run"), "mode");
    vector<string> files = methods;
    files.insert(files.end(), {"query", "start", "startCheck", "fusedCheck", "refreshCheck",
                               "thresholdCheck", "uniformCheck"});
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(batches, files, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,method,batch,solved,updated,mixed\n";
    else
        cout << setprecision(10) << "scene,scope,round,method,total_us\n";
    mt19937 rng(check ? 0 : stoul(argv[2]));
    auto order = scenes;
    shuffle(order.begin(), order.end(), rng);
    vector<pair<U, U>> variants;
    for (U m = 0; m < methods.size(); m++)
        for (U count : sizes)
            variants.push_back({m, count});
    for (string name : order) {
        Run c(name, check);
        c.upload(g);
        if (check)
            for (U m = 4; m < methods.size(); m++)
                c.run(g, m, batches, true, true);
        for (int r = check ? 0 : -2; r < (check ? 1 : 9); r++) {
            shuffle(variants.begin(), variants.end(), rng);
            for (auto [m, n] : variants) {
                double t = c.run(g, m, n, check);
                if (!check && r >= 0)
                    cout << name << "," << n << "," << r << "," << methods[m] << "," << t << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
