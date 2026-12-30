#include "../paired-bounds/tiles.hpp"

const vector<string> scenes = {"steady",    "oldFlip",  "flip",  "jump",    "blip",
                               "thirdAxis", "midpoint", "three", "oblique", "independent",
                               "drift",     "patches",  "rough", "limits",  "fraction"};
const vector<string> methods = {"direct",  "five",      "choose",     "fused",    "refresh",
                                "uniform", "delay",     "pair",       "chord",    "fan",
                                "small",   "densePair", "denseChord", "denseFan", "rounded"};
const vector<U> sizes = {1, 2, 4, 8};

bool packed(U m) { return m >= 10; }
bool two(U m) { return m >= 7 && m != 10; }
U policy(U m) { return m == 10 ? 1 : (m > 10 ? m - 11 + 4 : m - 3); }
string firstKernel(U m) { return string(packed(m) ? "small" : "wide") + (two(m) ? "Two" : "One"); }

struct Plane {
    int64_t lo, hi, x, y;
};
Plane add(Plane a, int64_t u, Plane b, int64_t v) {
    return {a.lo * u + b.lo * v, a.hi * u + b.hi * v, a.x * u + b.x * v, a.y * u + b.y * v};
}
// Independently check all four corners in signed 64-bit arithmetic.
int proof(Plane plane, int64_t scale, Plane receiver, bool roundLower = false) {
    auto p = add(plane, 1, receiver, -scale);
    bool all = true, none = true;
    for (int x : {0, 7})
        for (int y : {0, 7}) {
            all &= p.lo + p.x * x + p.y * y >= (roundLower ? 1 - scale : 0);
            none &= p.hi + p.x * x + p.y * y < 0;
        }
    return all ? 64 : none ? 0 : -1;
}

int inside(Plane a, Plane b, Plane v, U mode) {
    if (mode == 5)
        return proof(add(a, 1, b, 1), 2, v);
    if (mode < 6)
        return -1;
    int result = -1;
    for (int axis : {0, 1}) {
        int64_t first = axis ? a.y : a.x, second = axis ? b.y : b.x, value = axis ? v.y : v.x;
        if (first > second) {
            swap(first, second);
            swap(a, b);
        }
        if (first < value && value < second) {
            int r = proof(add(a, second - value, b, value - first), second - first, v, mode == 7);
            if (r >= 0) {
                test(result < 0 || result == r, "contradictory certificates");
                result = r;
            }
        }
    }
    int middle = proof(add(a, 1, b, 1), 2, v);
    test(middle < 0 || result == middle, "missed midpoint");
    return result;
}

struct Run : Tiles {
    Run(string name, bool check)
        : Tiles(name == "rough" || name == "patches" ? name : "badOrigin", false, 783617) {
        scene = name;
        mt19937 gen(7801);
        if (name == "oldFlip" || name == "drift") {
            for (U q = 0; q < N * batches; q++) {
                U r = addr(q, 3);
                if (name == "oldFlip" && (q / N) % 2) {
                    receiver[r + 32] += 5;
                    receiver[r + 64] -= 4;
                } else if (name == "drift") {
                    receiver[r + 32] += int(gen() % 3) - 1;
                    receiver[r + 64] += int(gen() % 3) - 1;
                }
            }
        } else if (name != "steady" && name != "rough" && name != "patches") {
            create();
        }
        for (U q = 0; q < N * batches; q++) {
            U r = addr(q, 3);
            test(abs(receiver[r + 32]) <= 64 && abs(receiver[r + 64]) <= 64 && receiver[r] >= -2048 &&
                     receiver[r] <= 67583,
                 "receiver domain");
        }
        if (check)
            reference();
    }

    // All thresholds below come from generator parameters. No classification
    // is fed back to a shader or used to pick a method.
    void create() {
        mt19937 gen(7139951);
        bool mid = scene == "midpoint", third = scene == "thirdAxis", three = scene == "three";
        bool skew = scene == "oblique", loose = scene == "independent", extreme = scene == "limits";
        for (U id = 0; id < N; id++) {
            int origin = 24000 + int(gen() % 12000), sign = (gen() & 1) ? 1 : -1;
            int baseX = int(gen() % 17) - 8, baseY = int(gen() % 17) - 8;
            if (scene == "fraction") {
                // The continuous envelope has minimum -7/3, while all integer
                // samples are >= -2. A and B alternate with that level.
                for (U j = 0; j < 64; j++) {
                    int x = int(j % 8), y = int(j / 8);
                    int z = origin + baseX * x + baseY * y + max(-x, 2 * x - 7);
                    original[id * 64 + j] = layout[indexOf(id, j)] = z;
                }
                for (U b = 0; b < batches; b++) {
                    U r = addr(id + b * N, 3);
                    receiver[r] = origin + (b == 0 ? 0 : b % 2 ? -7 : -2);
                    receiver[r + 32] = baseX + (b == 0 ? -1 : b % 2 ? 2 : 0);
                    receiver[r + 64] = baseY;
                }
                continue;
            }
            int c = third ? 2 : 3;
            int low = third || skew ? -3 : -4, high = third || skew ? 6 : 4;
            int dx = skew ? ((gen() & 1) ? -1 : 1) : 1, dy = skew ? ((gen() & 1) ? -2 : 2) : 0;
            if (extreme) {
                origin = id % 2 ? 65535 : 0;
                baseX = baseY = 0;
            }
            for (U j = 0; j < 64; j++) {
                int x = int(j % 8), y = int(j / 8);
                int t = dx * (x - c) + dy * (y - 3);
                int z = max(low * t, high * t);
                if (three)
                    z = max(z, 5 * (y - 3));
                if (skew || loose)
                    z += int(gen() % 5) - 2;
                int value = origin + baseX * x + baseY * y + sign * z;
                if (extreme)
                    value = origin;
                test(value >= 0 && value <= 65535, "depth");
                original[id * 64 + j] = layout[indexOf(id, j)] = value;
            }
            for (U b = 0; b < batches; b++) {
                int slope = b % 2 ? high : low;
                if (scene == "jump" && b)
                    slope = high;
                if (scene == "blip" && b != 1)
                    slope = low;
                if ((mid || third || skew) && b >= 2 && !(b % 2))
                    slope = 0;
                int x = slope * dx, y = slope * dy, pad = skew ? 2 : 0;
                if (three) {
                    x = b % 3 == 0 ? low : b % 3 == 1 ? high : 0;
                    y = b % 3 == 2 ? 5 : 0;
                }
                if (skew && b >= 2 && !(b % 2))
                    y += int(gen() % 3) - 1;
                if (loose) {
                    x = int(gen() % 13) - 6;
                    y = int(gen() % 13) - 6;
                    pad = int(gen() % 25) - 12;
                }
                int r = addr(id + b * N, 3);
                receiver[r] = origin - sign * (c * x + 3 * y + pad) + int(sign < 0);
                receiver[r + 32] = baseX + sign * x;
                receiver[r + 64] = baseY + sign * y;
                if (extreme) {
                    receiver[r] = origin + int(gen() % 2049) - 1024;
                    receiver[r + 32] = b < 2 ? (b ? 64 : -64) : int(gen() % 129) - 64;
                    receiver[r + 64] = b < 2 ? receiver[r + 32] : int(gen() % 129) - 64;
                }
            }
        }
    }

    Plane scan(U id, Plane v) {
        v.lo = INT64_MAX;
        v.hi = INT64_MIN;
        for (int j = 0; j < 64; j++) {
            int64_t z = original[64 * id + j] - v.x * (j % 8) - v.y * (j / 8);
            v.lo = min(v.lo, z);
            v.hi = max(v.hi, z);
        }
        return v;
    }

    vector<Plane> all;
    void auditRun(Device &g, U m, const int *out) {
        int width = packed(m) ? 2 : 4;
        vector<U> expected(width * N * (two(m) ? 2 : 1));
        array<U, batches> first{}, second{}, combined{}, changed{}, mixed{};
        if (all.empty()) {
            all.resize(N * batches);
            for (U q = 0; q < all.size(); q++) {
                U r = addr(q, 3);
                all[q] = scan(q % N, {0, 0, receiver[r + 32], receiver[r + 64]});
            }
        }
        for (U i = 0; i < N; i++) {
            Plane a{}, b{}, past{};
            auto save = [&](U index, Plane p) {
                U k = addr(i, width) + index * width * N;
                if (packed(m)) {
                    expected[k] = U(p.lo + 65536) | (U(p.x + 8192) << 18);
                    expected[k + 32] = U(p.hi + 65536) | (U(p.y + 8192) << 18);
                } else {
                    expected[k] = U(p.lo);
                    expected[k + 32] = U(p.hi);
                    expected[k + 64] = U(p.x);
                    expected[k + 96] = U(p.y);
                }
            };
            for (U j = 0; j < batches; j++) {
                U q = j * N + i, r = addr(q, 3);
                Plane v{receiver[r], receiver[r], receiver[r + 32], receiver[r + 64]};
                int solved = j ? proof(a, 1, v) : -1, stage = 1;
                if (j && two(m) && solved < 0) {
                    solved = proof(b, 1, v);
                    stage = 2;
                    if (solved < 0) {
                        solved = inside(a, b, v, policy(m));
                        stage = 3;
                    }
                }
                bool update = !j;
                auto same = [&](Plane p) { return p.x == v.x && p.y == v.y; };
                if (solved >= 0) {
                    test(truth[q] == solved, "proved wrong count");
                    first[j] += stage == 1;
                    second[j] += stage == 2;
                    combined[j] += stage == 3;
                } else {
                    stage = 0;
                    if (j && !same(a)) {
                        if (two(m))
                            update = !same(b);
                        else
                            update = policy(m) == 1 ||
                                     (policy(m) == 2 && (truth[q] == 0 || truth[q] == 64)) ||
                                     (policy(m) == 3 && same(past));
                    }
                }
                if (out[q] != truth[q] + 128 * stage + 512 * int(update))
                    throw runtime_error("trace " + scene + " " + methods[m] + " " + to_string(q));
                if (update) {
                    if (!j || !two(m))
                        a = all[q];
                    if (two(m))
                        b = all[q];
                    ++changed[j];
                }
                mixed[j] += truth[q] != 0 && truth[q] != 64;
                past = v;
            }
            save(0, a);
            if (two(m))
                save(1, b);
        }
        g.start();
        g.readback(5, expected.size() * 4);
        g.submit();
        test(!memcmp(g.ptr, expected.data(), expected.size() * 4), "final state");
        for (U b = 0; b < batches; b++)
            cout << scene << "," << methods[m] << "," << b << "," << first[b] << "," << second[b] << ","
                 << combined[b] << "," << changed[b] << "," << mixed[b] << "\n";
    }
    double run(Device &g, U m, U count, bool check, bool audit = false) {
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes * count, 0xbadbadbau);
            vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 8 * g.bytes, 0xcacacacau);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        g.beginTime();
        if (!m) {
            for (U i = 0; i < count; i++)
                g.dispatch("direct", i);
        } else if (m <= 2) {
            g.dispatch(methods[m]);
            g.sync();
            for (U i = 0; i < count; i++)
                g.dispatch("query", i);
        } else {
            g.dispatch(firstKernel(m) + (audit ? "Check" : ""));
            for (U i = 1; i < count; i++) {
                if (i == 1 || m >= 4)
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
    files.push_back("query");
    for (string name : {"wideOne", "wideTwo", "smallOne", "smallTwo"}) {
        files.push_back(name);
        files.push_back(name + "Check");
    }
    for (U i = 3; i < methods.size(); i++)
        files.push_back(methods[i] + "Check");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(batches, files, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,method,batch,first,second,combined,updated,mixed\n";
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
            for (U m = 3; m < methods.size(); m++)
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
