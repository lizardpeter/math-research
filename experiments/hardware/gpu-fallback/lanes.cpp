#include "../shadow-reuse/device.hpp"
#include <numeric>

struct Trial {
    string label;
    U n, hard, mode, seed;
};
const vector<Trial> trials = {{"zero", N, 0, 0, 5119},
                              {"tail", N, 37, 0, 5119},
                              {"oneEach", N, 4096, 1, 54131},
                              {"oneRandom", N, 4096, 0, 54131},
                              {"fourEach", N, 16384, 1, 54967},
                              {"fourRandom", N, 16384, 0, 54967},
                              {"fourBlocks", N, 16384, 2, 54967},
                              {"half", N, 65536, 0, 61183},
                              {"halfBlocks", N, 65536, 2, 61183},
                              {"full", N, N, 0, 8101},
                              {"small", 2048, 256, 0, 71191},
                              {"smallHalf", 2048, 1024, 0, 85355}};
const vector<string> algorithms = {"direct", "branch",  "local8", "local32", "queue1",
                                   "queue8", "queue32", "search", "hybrid"};
#if TRANSFER
const vector<U> sizes = {128};
const vector<U> selected = {0, 1, 2, 3, 7, 8};
#else
const vector<U> sizes = {64, 128, 256};
const vector<U> selected = {0, 1, 2, 3, 4, 5, 6};
#endif
struct Variant {
    U kind, threads;
    bool queued() const { return kind >= 4 && kind <= 6; }
    U lanes() const { return kind == 5 ? 8 : kind == 6 ? 32 : 1; }
    string label() const { return (kind == 9 ? "inspect" : algorithms[kind]) + to_string(threads); }
};

struct Input {
    Trial trial;
    vector<U> needs;
    vector<int> truth;
    Input(Trial spec, Device &g) : trial(spec), needs(N), truth(N) {
        U n = trial.n;
        vector<int> taps(64 * n), receivers(3 * N), summary(4 * n);
        vector<U> ids(n);
        iota(ids.begin(), ids.end(), 0u);
        mt19937 rng(trial.seed), perm(trial.seed + 101);
        if (trial.mode == 0)
            shuffle(ids.begin(), ids.end(), perm);
        else {
            vector<U> groups(n / 32);
            iota(groups.begin(), groups.end(), 0u);
            shuffle(groups.begin(), groups.end(), perm);
            for (U i = 0; i < n / 32; i++) {
                vector<U> lane(32);
                iota(lane.begin(), lane.end(), 0u);
                shuffle(lane.begin(), lane.end(), perm);
                for (U l = 0; l < 32; l++) {
                    U dest = trial.mode == 1 ? l * (n / 32) + i : 32 * i + l;
                    ids[dest] = 32 * groups[i] + lane[l];
                }
            }
        }
        vector<U> used(n);
        for (U j = 0; j < n; j++) {
            U id = ids[j];
            test(!used[id]++, "Not a permutation");
            bool hard = j < trial.hard;
            int a = 20000 + int(rng() % 24000), dx = int(rng() % 31) - 15, dy = int(rng() % 31) - 15;
            int off = hard ? 0 : (rng() & 1) ? 15 : -15;
            int row[64];
            for (int k = 0; k < 64; k++) {
                int e = int(rng() % 7) - 3;
                if (k == 0 || k == 7 || k == 56)
                    e = 0;
                if (hard && k == 21)
                    e = -5;
                if (hard && k == 33)
                    e = 5;
                row[k] = a + dx * (k % 8) + dy * (k / 8) + off + e;
                taps[(id & ~31u) * 64 + (id & 31u) * 8 + (k / 8) * 256 + k % 8] = row[k];
            }
            int64_t lo = INT64_MAX, hi = INT64_MIN;
            for (int k = 0; k < 64; k++) {
                int64_t e = 7LL * row[k] - 7LL * dx * (k % 8) - 7LL * dy * (k / 8);
                lo = min(lo, e);
                hi = max(hi, e);
            }
            U s = addr(id, 4);
            summary[s] = int(lo);
            summary[s + 32] = int(hi);
            summary[s + 64] = 7 * dx;
            summary[s + 96] = 7 * dy;
            for (U q = id; q < N; q += n) {
                U b = addr(q, 3);
                int intercept = a + int((q / n) % 7) - 3;
                receivers[b] = intercept;
                receivers[b + 32] = dx;
                receivers[b + 64] = dy;
                int total = 0;
                for (int k = 0; k < 64; k++)
                    total += int64_t(row[k]) >=
                             int64_t(intercept) + int64_t(dx) * (k % 8) + int64_t(dy) * (k / 8);
                test(hard == (total > 0 && total < 64), "wrong difficulty");
                truth[q] = total;
                needs[q] = hard;
            }
        }
        g.start();
        g.upload(5, 0, taps.data(), 64 * n);
        g.upload(1, 64 * N, receivers.data(), 3 * N);
        g.upload(2, 67 * N, summary.data(), 4 * n);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    void inspect(const U *p, U group) {
        U empty = 0, one = 0, few = 0, some = 0, full = 0;
        for (U i = 0; i < N; i += 32) {
            U n = accumulate(needs.begin() + i, needs.begin() + i + 32, 0u);
            for (U j = 0; j < 32; j++)
                test(p[i + j] == ((32u << 16) | (j << 8) | (n << 1) | needs[i + j]),
                     "expected 32 consecutive lanes");
            empty += n == 0;
            one += n == 1;
            few += n >= 2 && n <= 4;
            some += n >= 5 && n < 32;
            full += n == 32;
        }
        cout << trial.label << "," << group << "," << trial.n << "," << trial.seed << ","
             << trial.hard * (N / trial.n) << ",32," << empty << "," << one << "," << few << "," << some
             << "," << full << "\n";
    }
    void auditQueue(Device &g, const Variant &v) {
        g.start();
        g.readback(3, 4ull * (N + 32));
        g.submit();
        auto p = static_cast<const U *>(g.ptr);
        U count = trial.hard * (N / trial.n);
        U gx = (count * v.lanes() + 2 * v.threads - 1) / (2 * v.threads);
        test(p[0] == gx && p[1] == 2 && p[2] == 1 && p[3] == count, "incorrect indirect dispatch");
        vector<U> seen(N);
        for (U j = 0; j < count; j++) {
            U q = p[j + 32];
            test(q < N && needs[q] && !seen[q]++, "wrong queue element");
        }
        test(seen == needs, "lost query");
    }
    double run(Device &g, Variant v, bool check) {
        g.start();
        g.bind(0, trial.n);
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[v.kind == 7 ? 3 : 0].id, 0, g.bytes, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        if (v.queued()) {
            U initial[4] = {0, 2, 1, 0};
            vkCmdUpdateBuffer(g.cb, g.bufs[3].id, 0, sizeof(initial), initial);
            g.barrier(g.TR, g.CS | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        }
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(v.label()));
        vkCmdDispatch(g.cb, N / v.threads, 1, 1);
        if (v.queued()) {
            g.barrier(g.CS, g.CS | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
            vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(v.label() + "Work"));
            vkCmdDispatchIndirect(g.cb, g.bufs[3].id, 0);
        }
        g.endTime();
        if (check)
            g.readback(v.kind == 7 ? 3 : 0, g.bytes);
        g.submit();
        double us = g.elapsed();
        if (check) {
            if (v.kind == 9)
                inspect(static_cast<const U *>(g.ptr), v.threads);
            else if (memcmp(g.ptr, truth.data(), g.bytes))
                throw runtime_error("answers " + trial.label + " " + v.label());
            if (v.queued())
                auditQueue(g, v);
        }
        return us;
    }
};
int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run seed");
    string task = argv[1];
    bool check = task == "check", stats = task == "stats";
    test((argc == 2 && (stats || check)) || (argc == 3 && task == "run"), "mode");
    vector<string> files;
    vector<Variant> variants;
    for (U group : sizes) {
        files.push_back(Variant{9, group}.label());
        for (U i : selected) {
            Variant v{i, group};
            variants.push_back(v);
            files.push_back(v.label());
            if (v.queued())
                files.push_back(v.label() + "Work");
        }
    }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(2, files, 1, stats, {}, true);
    if (stats)
        return 0;
    if (check)
        cout << "scene,group,tiles,seed,hard,width,empty,one,two_to_four,five_to_31,full\n";
    else
        cout << setprecision(10) << "scene,group,round,method,total_us\n";
    auto order = trials;
#if TRANSFER
    for (auto &t : order)
        t.seed += 10003;
#endif
    mt19937 rng(check ? 0 : stoul(argv[2]));
    shuffle(order.begin(), order.end(), rng);
    for (auto trial : order) {
        Input c(trial, g);
        if (check)
            for (U t : sizes)
                c.run(g, {9, t}, true);
        for (int r = check ? 0 : -2; r < (check ? 2 : 9); r++) {
            shuffle(variants.begin(), variants.end(), rng);
            for (auto v : variants) {
                double t = c.run(g, v, check);
                if (!check && r >= 0)
                    cout << trial.label << "," << v.threads << "," << r << "," << algorithms[v.kind]
                         << "," << t << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
