#include "tiles.hpp"

const vector<string> scenes = {"flatSpike", "slope",    "blocks",  "shuffle",
                               "badOrigin", "badEdges", "patches", "rough"};
const vector<string> names = {"direct", "range", "corner", "both",
                              "packed", "inset", "median", "directU"};
const vector<string> scopes = {"first", "build8", "ready8"};
U words(U m) { return m == 1 ? 2 : m == 3 ? 6 : 4; }
bool proof(U m) { return m >= 1 && m <= 6; }
int mid(int a, int b, int c) {
    array<int, 3> v = {a, b, c};
    sort(v.begin(), v.end());
    return v[1];
}

struct Case : Tiles {
    using Tiles::Tiles;
    vector<int> combined;
    void checkStored(Device &g, U m) {
        U size = words(m);
        g.start();
        g.readback(5, size * g.bytes);
        g.submit();
        const int *v = static_cast<const int *>(g.ptr);
        for (U id = 0; id < N; id++) {
            U s = addr(id, size);
            const int *d = original.data() + 64 * id;
            auto extrema = minmax_element(d, d + 64);
            int mn = *extrema.first, mx = *extrema.second;
            if (m == 1 || m == 3)
                test(v[s + (size - 2) * 32] == mn && v[s + (size - 1) * 32] == mx, "range summary");
            if (m == 1)
                continue;
            int dx = d[7] - d[0], dy = d[56] - d[0];
            if (m == 5) {
                dx = d[14] - d[9];
                dy = d[49] - d[9];
            }
            if (m == 6) {
                dx = mid(dx, d[31] - d[24], d[63] - d[56]);
                dy = mid(dy, d[59] - d[3], d[63] - d[7]);
            }
            int64_t lo = INT64_MAX, hi = INT64_MIN;
            for (int j = 0; j < 64; j++) {
                int64_t e = (m == 5 ? 5LL : 7LL) * d[j] - int64_t(dx) * (j % 8) - int64_t(dy) * (j / 8);
                lo = min(lo, e);
                hi = max(hi, e);
            }
            test(v[s] == lo && v[s + 32] == hi, "residual summary");
            if (m == 4) {
                test(abs(dx) < 32768 && abs(dy) < 32768, "slope packing");
                U slopes = U(v[s + 64]), pair = U(v[s + 96]);
                test(int16_t(slopes & 65535u) == dx && int16_t(slopes >> 16) == dy, "packed slopes");
                test(int(pair & 65535u) == mn && int(pair >> 16) == mx, "packed extrema");
            } else
                test(v[s + 64] == dx && v[s + 96] == dy, "slope summary");
        }
    }

    double run(Device &g, U m, U scope, bool check, bool audit = false) {
        U n = scope ? batches : 1;
        bool make = proof(m);
        string pipeline = names[m] + (audit ? "Check" : "");
        auto build = [&]() {
            g.dispatch(names[m] + "Build");
            g.sync();
        };
        if (scope == 2 && make) {
            g.start();
            g.bind();
            build();
            g.submit();
        }
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, n * g.bytes, 0xbadbadbau);
            if (make && scope != 2)
                vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, words(m) * g.bytes, 0xccccccccu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        g.beginTime();
        if (make && scope != 2)
            build();
        for (U b = 0; b < n; b++)
            g.dispatch(pipeline, b);
        g.endTime();
        if (check)
            g.readback(3, n * g.bytes);
        g.submit();
        double time = g.elapsed();
        if (check) {
            const int *p = static_cast<const int *>(g.ptr);
            if (audit) {
                U solved = 0, groups = 0, full = 0;
                if (m == 1)
                    combined.assign(p, p + N * n);
                if (m == 2)
                    for (U q = 0; q < N * n; q++)
                        if (p[q] != -1)
                            combined[q] = p[q];
                if (m == 3 || m == 4)
                    test(!memcmp(p, combined.data(), n * g.bytes), "Coverage differs from union");
                for (U q = 0; q < N * n; q++) {
                    if (p[q] == -1)
                        continue;
                    test((p[q] == 0 || p[q] == 64) && p[q] == truth[q], "Incorrect early return");
                    solved++;
                    full += p[q] == 64;
                }
                for (U q = 0; q < N * n; q += 32)
                    groups += find(p + q, p + q + 32, -1) != p + q + 32;
                cout << scene << "," << names[m] << "," << words(m) << "," << N * n << "," << uniform
                     << "," << solved << "," << full << "," << groups << "\n";
                checkStored(g, m);
            } else if (memcmp(p, truth.data(), n * g.bytes))
                throw runtime_error("Filter mismatch " + scene + " " + pipeline);
        }
        return time;
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run seed");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && task == "run"), "Mode");
    vector<string> files = names;
    for (U m = 1; m <= 6; m++) {
        files.push_back(names[m] + "Build");
        files.push_back(names[m] + "Check");
    }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(batches, files, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,method,words,queries,uniform,solved,all_pass,groups\n";
    else
        cout << setprecision(10) << "scene,scope,round,method,total_us\n";
    mt19937 rng(check ? 0 : stoul(argv[2]));
    auto order = scenes;
    vector<pair<U, U>> variants;
    for (U m = 0; m < names.size(); m++)
        for (U k = 0; k < scopes.size(); k++)
            variants.push_back({m, k});
    shuffle(order.begin(), order.end(), rng);
    for (auto name : order) {
        Case c(name, check);
        c.upload(g);
        if (check)
            for (U m = 1; m <= 6; m++)
                c.run(g, m, 1, true, true);
        for (int r = check ? 0 : -2; r < (check ? 1 : 9); r++) {
            shuffle(variants.begin(), variants.end(), rng);
            for (auto [m, k] : variants) {
                double t = c.run(g, m, k, check);
                if (!check && r >= 0)
                    cout << name << "," << scopes[k] << "," << r << "," << names[m] << "," << t << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
