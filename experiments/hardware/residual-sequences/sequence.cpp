#include "../residual-packets/fixture.hpp"

constexpr U maxBatches = 16;
const vector<U> lengths{1, 2, 3, 4, 5, 6, 8, 12, 16};
struct Plan {
    string method, producer, query;
    U bits, group;
    bool fused;
};
const vector<Plan> plans{
    {"direct", "", "direct", 16, 1, false},        {"pair", "", "direct", 16, 2, false},
    {"four", "", "direct", 16, 4, false},          {"proof", "build16", "query16", 16, 1, false},
    {"byte", "build8", "query8", 8, 1, false},     {"nibble", "build4", "query4", 4, 1, false},
    {"first16", "fuse16", "query16", 16, 1, true}, {"first8", "fuse8", "query8", 8, 1, true},
    {"first4", "fuse4", "query4", 4, 1, true}};
const vector<string> entries{"direct", "doubleQ", "quadQ", "build16", "build8", "build4",
                             "fuse16", "fuse8",   "fuse4", "query16", "query8", "query4"};

struct Trial {
    U method, n;
};

struct Stream : Field {
    vector<int> queries;
    vector<U> truth, source, bytes, nibbles;
    uint64_t sum = 0, changes = 0;
    explicit Stream(Path p, bool verify)
        : Field(p), queries(3 * N * maxBatches), truth(N * maxBatches) {
        test(cfg.tiles == N, "one query per tile per batch");
        source = encode({16, 16, 32, 0, 0});
        if (verify) {
            bytes = encode({8, 32, 32, 0, 0});
            nibbles = encode({4, 64, 32, 0, 0});
        }
        // The first batch is the exact earlier workload. Later batches vary
        // the receiver plane while keeping the same set of unresolved tiles.
        const int shifts[]{-3, 3, -1, 1, -2, 2, 0};
        for (U t = 0; t < maxBatches; t++) {
            for (U q = 0; q < N; q++) {
                U i = addr(q, 3), b = addr(q, 4), j = 3 * N * t + i;
                int dx = summary[b + 64], dy = summary[b + 96];
                int sx = inputs[i + 32] - dx, sy = inputs[i + 64] - dy;
                for (U turn = 0; turn < t % 4; turn++) {
                    int tmp = sx;
                    sx = -sy;
                    sy = tmp;
                }
                int start = inputs[i] + 3 + shifts[t % 7], x = dx + sx, y = dy + sy;
                queries[j] = start;
                queries[j + 32] = x;
                queries[j + 64] = y;
                int lo = start + 7 * (min(sx, 0) + min(sy, 0));
                int hi = start + 7 * (max(sx, 0) + max(sy, 0));
                bool open = hi > summary[b] && lo <= summary[b + 32];
                test(open == bool(hard[q]), "proof mask changed");
                U hits = 0;
                for (int k = 0; k < 64; k++)
                    hits += int64_t(raw[64 * q + k]) >=
                            int64_t(start) + int64_t(x) * (k % 8) + int64_t(y) * (k / 8);
                if (t == 0)
                    test(hits == expected[q], "changed first camera");
                if (!open)
                    test(hits == (hi <= summary[b] ? 64u : 0u), "bad early result");
                sum += hits;
                changes += t > 0 && hits != truth[(t - 1) * N + q];
                truth[t * N + q] = hits;
            }
        }
    }
    void upload(Device &g) {
        g.start();
        g.upload(0, 0, source.data(), U(source.size()));
        g.upload(1, U(source.size()), queries.data(), U(queries.size()));
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    void inspectMap(Device &g, const Plan &p) {
        auto compare = [&](U slot, const auto &v) {
            g.start();
            g.readback(slot, v.size() * 4);
            g.submit();
            test(!memcmp(g.ptr, v.data(), v.size() * 4), "producer mismatch");
        };
        compare(2, summary);
        if (p.bits == 8)
            compare(5, bytes);
        if (p.bits == 4)
            compare(5, nibbles);
    }
    double run(Device &g, const Plan &p, U n, bool check) {
        bool setup = !p.producer.empty();
        U answers = n ? n : U(p.fused);
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, maxBatches * g.bytes, 0xccccccccu);
            if (setup) {
                vkCmdFillBuffer(g.cb, g.bufs[2].id, 0, 4 * g.bytes, 0xffffffffu);
                // Overflow slots are left untouched and encode() puts zero there.
                if (p.bits < 16)
                    vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 2 * p.bits * g.bytes, 0);
            }
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        if (setup) {
            g.dispatch(p.producer);
            if (n > U(p.fused))
                g.sync();
        }
        // Each dispatch writes a disjoint batch range.
        U pos = U(p.fused);
        while (pos < n) {
            U left = n - pos;
            if (p.group == 4 && left >= 4) {
                g.dispatch("quadQ", pos);
                pos += 4;
            } else if (p.group >= 2 && left >= 2) {
                g.dispatch("doubleQ", pos);
                pos += 2;
            } else {
                g.dispatch(p.query, pos);
                pos++;
            }
        }
        g.endTime();
        if (answers)
            g.readback(3, answers * g.bytes);
        g.submit();
        if (answers && memcmp(g.ptr, truth.data(), answers * g.bytes))
            throw runtime_error("coverage mismatch " + cfg.name + " " + p.method + " " +
                                to_string(n));
        if (check && setup)
            inspectMap(g, p);
        return g.elapsed();
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run launch");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    U launch = argc == 3 ? stoul(argv[2]) : 0;
    test(((stats || check) && argc == 2) || (task == "run" && launch >= 1 && launch <= 5), "mode");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(maxBatches, entries, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,seed,hard,over4,over8,first_sum,sum,changes,trials,answers,maps\n";
    else
        cout << "scene,batches,round,method,us\n";
    vector<Trial> trials;
    for (U i = 0; i < plans.size(); i++) {
        for (U n : lengths)
            if (n >= plans[i].group)
                trials.push_back({i, n});
        if (!plans[i].producer.empty())
            trials.push_back({i, 0});
    }
    mt19937 rng(90197 + launch);
    auto order = paths;
    shuffle(order.begin(), order.end(), rng);
    for (auto p : order) {
        if (p.tiles != N)
            continue;
        Stream data(p, check);
        data.upload(g);
        // Same number of conditioning queries as the sustained layout sweep.
        for (int t = 0; t < (check ? 1 : 32); t++) {
            g.start();
            g.bind();
            for (int i = 0; i < 32; i++) {
                g.dispatch("direct");
                g.sync();
            }
            g.submit();
        }
        uint64_t answers = 0, maps = 0;
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(trials.begin(), trials.end(), rng);
            for (Trial tr : trials) {
                const Plan &m = plans.at(tr.method);
                double us = data.run(g, m, tr.n, check);
                if (check) {
                    answers += uint64_t(tr.n ? tr.n : U(m.fused)) * N;
                    maps += !m.producer.empty();
                } else if (r >= 0)
                    cout << p.name << "," << tr.n << "," << r << "," << m.method << ","
                         << setprecision(12) << us << "\n";
            }
        }
        if (check)
            cout << p.name << "," << p.seed << ","
                 << accumulate(data.hard.begin(), data.hard.end(), 0ull) << "," << data.above4
                 << "," << data.above8 << ","
                 << accumulate(data.expected.begin(), data.expected.end(), 0ull) << "," << data.sum
                 << "," << data.changes << "," << trials.size() << "," << answers << "," << maps
                 << "\n";
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
