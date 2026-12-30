#include "../paired-bounds/tiles.hpp"

const vector<string> methods = {"direct", "corner", "packed", "median",
                                "choose", "five",   "least",  "anchor"};
const vector<string> scenes = {"badOrigin", "badEdges", "single",  "fiveSpikes", "cluster",
                               "drift",     "jump",     "patches", "rough"};

struct Study : Tiles {
    Study(string name, bool check)
        : Tiles(name, false, (name == "badOrigin" || name == "badEdges") ? 60491 : 315071) {
        mt19937 gen(155903), wobble(121321);
        for (U id = 0; id < N; id++) {
            if (name == "badOrigin" || name == "badEdges" || name == "rough" || name == "patches")
                break;
            U r = addr(id, 3);
            int sign = original[id * 64] >= receiver[r] ? 1 : -1;
            int count = name == "single" ? 1 : name == "cluster" ? 9 : 5;
            int left = int(gen() % 6), top = int(gen() % 6);
            uint64_t marked = 0;
            for (int j = 0; j < count; j++) {
                U k;
                do {
                    k = name == "cluster" ? U(left + j % 3 + 8 * (top + j / 3)) : gen() % 64;
                } while ((marked >> k) & 1);
                marked |= uint64_t(1) << k;
                int d = original[id * 64 + k] + sign * int(12 + gen() % 25);
                original[id * 64 + k] = layout[indexOf(id, k)] = d;
            }
            if (name == "drift") {
                for (U t = 0; t < batches; t++) {
                    U a = addr(id + t * N, 3);
                    receiver[a + 32] += int(wobble() % 3) - 1;
                    receiver[a + 64] += int(wobble() % 3) - 1;
                }
            }
            if (name == "jump") {
                // The first slope is stale for all seven subsequent batches.
                receiver[r + 32] += 5;
                receiver[r + 64] -= 4;
            }
        }
        if (check)
            reference();
    }
    void verify(Device &g, U m) {
        g.start();
        g.readback(5, 4 * g.bytes);
        g.submit();
        auto output = static_cast<const int *>(g.ptr);
        for (U i = 0; i < N; i++) {
            U s = addr(i, 4), a = addr(i, 3);
            auto d = original.data() + 64 * i;
            auto slope = [&](bool horizontal) {
                if (m == 7)
                    return 7 * receiver[a + (horizontal ? 32 : 64)];
                if (m == 6) {
                    int64_t v = 0;
                    for (int k = 0; k < 64; k++)
                        v += int64_t(d[k]) * (2 * (horizontal ? k % 8 : k / 8) - 7);
                    return int((v + (v < 0 ? -48 : 48)) / 96);
                }
                int u[5], n = m == 5 ? 5 : 3;
                int rows[5] = {0, 3, 7, 1, 5};
                for (int j = 0; j < n; j++) {
                    int t = rows[j];
                    u[j] = horizontal ? d[8 * t + 7] - d[8 * t] : d[t + 56] - d[t];
                }
                if (m == 1 || m == 2)
                    return u[0];
                sort(u, u + n);
                return u[n / 2];
            };
            auto interval = [&](int x, int y) {
                int64_t lo = INT64_MAX, hi = INT64_MIN;
                for (int k = 0; k < 64; k++) {
                    int64_t v = 7LL * d[k] - int64_t(x) * (k % 8) - int64_t(y) * (k / 8);
                    lo = min(lo, v);
                    hi = max(hi, v);
                }
                return array<int, 4>{int(lo), int(hi), x, y};
            };
            auto v = interval(slope(true), slope(false));
            if (m == 4) {
                auto c = interval(d[7] - d[0], d[56] - d[0]);
                if (c[1] - c[0] < v[1] - v[0])
                    v = c;
            }
            if (m == 2) {
                auto ext = minmax_element(d, d + 64);
                test(abs(v[2]) < 32768 && abs(v[3]) < 32768 && *ext.first >= 0 && *ext.second <= 65535,
                     "packing domain");
                v[2] = int((U(v[2]) & 65535u) | (U(v[3]) << 16));
                v[3] = int(U(*ext.first) | (U(*ext.second) << 16));
            }
            for (int j = 0; j < 4; j++)
                test(v[j] == output[s + 32 * j], "stored field mismatch");
        }
    }
    double run(Device &g, U m, U count, bool check, bool audit = false) {
        string kernel = m == 0 ? "direct" : m == 2 ? "packed" : "plane";
        if (audit)
            kernel += "Check";
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, count * g.bytes, 0xcacacacau);
            vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 4 * g.bytes, 0xbadbadbau);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        g.beginTime();
        if (m) {
            g.dispatch(methods[m] + "Build");
            g.sync();
        }
        for (U i = 0; i < count; i++)
            g.dispatch(kernel, i);
        g.endTime();
        if (check)
            g.readback(3, count * g.bytes);
        g.submit();
        double elapsed = g.elapsed();
        if (check) {
            auto p = static_cast<const int *>(g.ptr);
            if (audit) {
                U full = 0, first = 0, solved = 0, same = 0, agreements = 0, groups = 0;
                for (U q = 0; q < count * N; q++) {
                    U a = addr(q % N, 3), r = addr(q, 3);
                    bool exact =
                        (receiver[a + 32] == receiver[r + 32] && receiver[a + 64] == receiver[r + 64]);
                    bool uniformNow = truth[q] == 0 || truth[q] == 64;
                    if (m == 7 && exact)
                        test((p[q] >= 0) == uniformNow,
                             "equal slopes must classify all uniform footprints");
                    same += exact;
                    agreements += exact && uniformNow;
                    full += q < N && uniformNow;
                    if (p[q] == -1)
                        continue;
                    test((p[q] == 0 || p[q] == 64) && p[q] == truth[q], "unsafe proof");
                    solved++;
                    first += q < N;
                }
                for (U q = 0; q < count * N; q += 32)
                    groups += find(p + q, p + q + 32, -1) != p + q + 32;
                cout << scene << "," << methods[m] << "," << uniform << "," << solved << "," << full
                     << "," << first << "," << same << "," << agreements << "," << groups << "\n";
                verify(g, m);
            } else if (memcmp(p, truth.data(), count * g.bytes))
                throw runtime_error("answer mismatch " + scene + " " + methods[m]);
        }
        return elapsed;
    }
};
int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run seed");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && task == "run"), "unknown mode");
    vector<string> files = {"direct", "plane", "packed", "planeCheck", "packedCheck"};
    for (U i = 1; i < methods.size(); i++)
        files.push_back(methods[i] + "Build");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(batches, files, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,method,uniform,solved,first_uniform,first_solved,equal_slope,equal_uniform,"
                "groups\n";
    else
        cout << setprecision(10) << "scene,scope,round,method,total_us\n";
    mt19937 rng(check ? 0 : stoul(argv[2]));
    auto order = scenes;
    vector<pair<U, U>> variants;
    for (U m = 0; m < methods.size(); m++)
        for (U count : {1u, batches})
            variants.push_back({m, count});
    shuffle(order.begin(), order.end(), rng);
    for (auto name : order) {
        Study c(name, check);
        c.upload(g);
        if (check)
            for (U m = 1; m < methods.size(); m++)
                c.run(g, m, batches, true, true);
        for (int r = check ? 0 : -2; r < (check ? 1 : 9); r++) {
            shuffle(variants.begin(), variants.end(), rng);
            for (auto [m, n] : variants) {
                double t = c.run(g, m, n, check);
                if (!check && r >= 0)
                    cout << name << "," << (n == 1 ? "first" : "build8") << "," << r << ","
                         << methods[m] << "," << t << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
