#include "../../hardware/shadow-updates/stream.hpp"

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

struct Case {
    string scene;
    vector<int> original, layout, receiver, truth;
    U uniform = 0;
    vector<int> combined;
    Case(string name, bool check)
        : scene(name), original(64 * N), layout(64 * N), receiver(3 * N * batches) {
        vector<U> dest(N);
        iota(dest.begin(), dest.end(), 0u);
        if (name == "shuffle") {
            mt19937 perm(19349);
            shuffle(dest.begin(), dest.end(), perm);
        }
        mt19937 gen(60491);
        for (U logical = 0; logical < N; logical++) {
            U id = dest[logical];
            // The two mixture cases differ only by a bijection of whole tiles.
            bool mix = name == "blocks" || name == "shuffle";
            bool flat = name == "flatSpike" || (mix && logical < N / 2);
            bool rough = name == "rough" || (mix && ((logical / 32) % 8 == 7));
            bool origin = flat || name == "badOrigin", edges = name == "badEdges";
            int center = 24000 + int(gen() % 12000), sign = (gen() & 1) ? 1 : -1;
            int vx = (gen() & 1) ? 1 : -1, vy = (gen() & 1) ? 1 : -1;
            int dx = flat ? 0 : vx * int(6 + gen() % 6), dy = flat ? 0 : vy * int(6 + gen() % 6);
            int shift = 9, curve = 0, step = 0;
            if (name == "patches") {
                dx = int(gen() % 17) - 8;
                dy = int(gen() % 17) - 8;
                curve = int(gen() % 7) - 3;
                shift = int(gen() % 25);
                step = int(gen() % 30);
            }
            for (U b = 0; b < batches; b++) {
                U r = addr(b * N + id, 3);
                receiver[r] = center + int(gen() % 5) - 2;
                receiver[r + 32] = dx;
                receiver[r + 64] = dy;
                if (name == "patches") {
                    receiver[r + 32] += int(gen() % 3) - 1;
                    receiver[r + 64] += int(gen() % 3) - 1;
                }
            }
            for (int j = 0; j < 64; j++) {
                int x = j % 8, y = j / 8;
                int z = shift + int(gen() % 3) - 1;
                if (j == 0 || j == 7 || j == 56)
                    z = shift;
                if (j == 0 && origin)
                    z += 18;
                if (edges && (j == 31 || j == 63 || j == 14))
                    z += 18;
                if (name == "patches") {
                    z += curve * ((x - 3) * (x - 3) + (y - 3) * (y - 3)) / 5;
                    if (x + 2 * y < 4)
                        z += step;
                }
                if (rough)
                    z = j == 24 ? -16 : j == 25 ? 16 : int(gen() % 63) - 31;
                int d = center + dx * x + dy * y + sign * z;
                test(d >= 0 && d <= 65535, "depth out of range");
                original[id * 64 + j] = layout[indexOf(id, j)] = d;
            }
        }
        if (check) {
            truth.resize(N * batches);
            for (U q = 0; q < N * batches; q++) {
                U r = addr(q, 3), p = (q % N) * 64;
                int count = 0;
                for (int j = 0; j < 64; j++) {
                    int64_t receiverDepth = int64_t(receiver[r]) + (j % 8) * int64_t(receiver[r + 32]) +
                                            (j / 8) * int64_t(receiver[r + 64]);
                    count += original[p + j] >= receiverDepth;
                }
                truth[q] = count;
                uniform += count == 0 || count == 64;
            }
        }
    }
    void upload(Device &g) {
        g.start();
        g.upload(0, 0, layout.data(), 64 * N);
        g.upload(1, 64 * N, receiver.data(), 3 * N * batches);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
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
