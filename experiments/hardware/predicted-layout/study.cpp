#include "../shadow-reuse/device.hpp"
#include <numeric>

constexpr U F = 6, G = N / 32;
const vector<string> names{"scatter", "adjacent", "jump",   "flip",
                           "mixed",   "random",   "repeat", "rough"};
const vector<string> methods{"four", "rotate", "lag", "current", "eight", "direct", "generate"};
const vector<string> builds{"build0", "build1", "build2", "build3", "build4", "build0", ""};
const vector<U> lengths{1, 4, 8};
U eta(U seed, U j) {
    U a = seed + j;
    return ((a ^ (a >> 7)) * 0x9e3779b9u) >> 29;
}
struct SceneData {
    string name;
    vector<U> params, expect, choices;
    vector<int> receiver;
    U changed = 0, hard = 0, selected = 0;
    uint64_t total = 0;
    explicit SceneData(string s)
        : name(s), params(2 * N * F), expect(8 * N * F), choices(G * F), receiver(N * F) {
        mt19937 rng(s == "repeat" ? 88299 : 76191), data(82133);
        for (U t = 0; t < F; t++) {
            for (U g = 0; g < G; g++) {
                bool adjacent = s == "adjacent" || (s == "jump" && t >= 3) ||
                                (s == "flip" && t % 2) || (s == "mixed" && g % 2);
                U mask = adjacent ? 15 : 0x01010101;
                if (s == "random" || s == "repeat") {
                    mask = 0;
                    while (__popcnt(mask) < 4)
                        mask |= 1u << (rng() % 32);
                }
                if (s == "rough")
                    mask = 0xffffffff;
                U previous = t ? choices[(t - 1) * G + g] : 0;
                int normal = 0, rotated = 0;
                for (U lane = 0; lane < 32; lane++) {
                    if (!(mask & (1u << lane)))
                        continue;
                    normal += ((mask >> (lane ^ 1)) & 1u);
                    rotated += ((mask >> (lane ^ 8)) & 1u);
                }
                U r = choices[t * G + g] = rotated > normal ? 3 : 0;
                selected += r != 0;
                changed += r != previous;
                for (U lane = 0; lane < 32; lane++) {
                    U q = g * 32 + lane, k = t * N + q;
                    U base = params[2 * k] = 20000 + data() % 20000;
                    U seed = params[2 * k + 1] = data();
                    bool open = (mask >> lane) & 1u;
                    hard += open;
                    int offset = open ? int(1 + data() % 4) : (data() & 1 ? -7 : 12);
                    receiver[k] = int(base) + offset;
                    U counts[8]{};
                    for (int j = 0; j < 64; j++) {
                        int64_t z = int64_t(base) + 3 * (j % 8) + 2 * (j / 8) + eta(seed, j);
                        for (int b = 0; b < 8; b++)
                            counts[b] +=
                                z >= int64_t(receiver[k]) + 3 * (j % 8) + 2 * (j / 8) + (b % 4);
                    }
                    for (U b = 0; b < 8; b++) {
                        expect[(8 * t + b) * N + q] = counts[b];
                        total += counts[b];
                    }
                }
            }
        }
    }
    void upload(Device &g) {
        g.start();
        g.upload(0, 0, params.data(), U(params.size()));
        g.upload(1, U(params.size()), receiver.data(), U(receiver.size()));
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    U rotation(U m, U t, U q) const {
        if (m == 1)
            return 3;
        if (m == 2 && t)
            return choices[(t - 1) * G + q / 32];
        if (m == 3)
            return choices[t * G + q / 32];
        return 0;
    }
    void verify(Device &g, U m, U t) {
        g.start();
        g.readback(2, (N + F * G) * 4ull);
        g.submit();
        auto words = static_cast<const U *>(g.ptr);
        if (m == 2)
            test(!memcmp(words + N, choices.data(), 4ull * (t + 1) * G), "prediction mismatch");
        for (U q = 0; q < N; q++)
            test(words[q] == (4 * params[2 * (t * N + q)] + rotation(m, t, q)),
                 "bad route or bound");
        g.start();
        g.readback(5, 64 * g.bytes);
        g.submit();
        U bad = 0;
#pragma omp parallel for num_threads(4) reduction(+ : bad)
        for (int i = 0; i < int(N); i++) {
            U q = U(i), k = t * N + q, r = rotation(m, t, q);
            U lane = q % 32, loc = (lane >> r) + (lane % (1u << r)) * (32 >> r);
            U run = m == 4 ? 8 : 4;
            for (U j = 0; j < 64; j++) {
                U off = (q / 32) * 2048 + (j / run) * 32 * run + loc * run + j % run;
                U z = params[2 * k] + 3 * (j % 8) + 2 * (j / 8) + eta(params[2 * k + 1], j);
                bad += words[off] != z;
            }
        }
        test(!bad, "bad depth");
    }
    double run(Device &g, U m, U n, bool check) {
        auto push = [&](U value) {
            vkCmdPushConstants(g.cb, g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &value);
        };
        g.start();
        g.bind();
        if (check) {
            for (U i : {2, 3, 5})
                vkCmdFillBuffer(g.cb, g.bufs[i].id, 0, VK_WHOLE_SIZE, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        for (U t = 0; t < F; t++) {
            if (m != 6) {
                push(t);
                g.dispatch(builds[m]);
                g.sync();
            }
            for (U b = 0; b < n; b++) {
                push(t + 16 * (b % 4) + (b + 1 == n ? 8 : 0));
                g.dispatch(methods[m], n * t + b);
            }
            if (t + 1 < F)
                g.sync();
            if (check && n == 8 && m != 6) {
                g.endTime();
                g.submit();
                verify(g, m, t);
                g.start();
                g.bind();
                g.beginTime();
            }
        }
        g.endTime();
        g.readback(3, F * n * g.bytes);
        g.submit();
        auto counts = static_cast<const U *>(g.ptr);
        for (U t = 0; t < F; t++)
            if (memcmp(counts + t * n * N, expect.data() + t * 8 * N, n * g.bytes))
                throw runtime_error("wrong count " + name + " " + methods[m]);
        return g.elapsed();
    }
};
int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "arguments");
    string mode = argv[1];
    bool check = mode == "check", stats = mode == "stats";
    U seed = argc == 3 ? stoul(argv[2]) : 0;
    test(((check || stats) && argc == 2) || (mode == "run" && argc == 3 && seed < 5), "mode");
    auto keys = methods;
    keys.insert(keys.end(), builds.begin(), builds.begin() + 5);
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    auto b = Device::bytes;
    Device g(F * 8, keys, 1, stats, {}, false,
             {2 * F * b, F * b, 2 * b, F * 8 * b, 64 * b, 64 * b});
    if (stats)
        return 0;
    if (check)
        cout << "case,hard,rotated,stale,coverage\n";
    else
        cout << "case,round,method,us\n";
    auto scenes = names;
    mt19937 rng(seed + 19287);
    shuffle(scenes.begin(), scenes.end(), rng);
    vector<pair<U, U>> jobs;
    for (U n : lengths)
        for (U m = 0; m < methods.size(); m++)
            jobs.emplace_back(m, n);
    for (auto s : scenes) {
        SceneData data(s);
        data.upload(g);
        if (check) {
            for (auto [m, n] : jobs)
                data.run(g, m, n, true);
            cout << s << "," << data.hard << "," << data.selected << "," << data.changed << ","
                 << data.total << "\n";
        } else {
            for (int i = 0; i < 16; i++)
                data.run(g, 0, 4, false);
            for (int r = -2; r < 5; r++) {
                shuffle(jobs.begin(), jobs.end(), rng);
                for (auto [m, n] : jobs) {
                    double us = data.run(g, m, n, false);
                    if (r >= 0)
                        cout << s << n << "," << r << "," << methods[m] << "," << setprecision(12)
                             << us << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
