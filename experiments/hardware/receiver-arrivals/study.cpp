#include "../residual-packets/fixture.hpp"
using Clock = chrono::steady_clock;
constexpr int M = 16384, W = 8;
const vector<string> scenes{"aligned", "shuffled", "sparse", "unrelated", "paced", "gaps", "late"};
const vector<string> paths55{"single", "ready", "four", "share", "place", "budget"};
struct Request {
    int id, z, x, y;
};
struct Series {
    vector<Request> requests, packed;
    vector<U> ref, answers;
    array<int, W> arrivals{};
    int matches = 0, ordered = 0;
    Series(string scene, const Field &d)
        : requests(M * W), packed(M * 4), ref(M * W), answers(M * W) {
        mt19937 rng(15271);
        vector<int> order(M);
        iota(order.begin(), order.end(), 0);
        for (int w = 0; w < W; w++) {
            if (scene == "shuffled" || scene == "sparse" || scene == "unrelated")
                shuffle(order.begin(), order.end(), rng);
            int gap = scene == "paced" ? 350 : scene == "gaps" ? 80 : 0;
            arrivals[w] =
                scene == "late" ? (w / 4) * 960 + (w % 4 == 3 ? 810 : (w % 4) * 25) : w * gap;
            vector<bool> seen(M);
            for (int i = 0; i < M; i++) {
                int slot = order[i];
                test(!seen[slot], "nonunique key");
                seen[slot] = true;
                bool independent = scene == "unrelated" || (scene == "sparse" && slot % 4 != 0);
                int tile = slot + M * ((slot * 7 + (independent ? w : 0)) & 7);
                int idx = w * M + i, a = addr(tile, 3);
                auto &r = requests[idx];
                r = {tile, d.inputs[a] + w % 7, d.inputs[a + 32], d.inputs[a + 64]};
                for (int j = 0; j < 64; j++)
                    ref[idx] += int64_t(d.raw[tile * 64 + j]) >=
                                int64_t(r.z) + int64_t(r.x) * (j % 8) + int64_t(r.y) * (j / 8);
                if (w % 4 == 3) {
                    bool same = true;
                    for (int b = 1; b < 4; b++)
                        same &= requests[idx - M * b].id == tile;
                    ordered += same;
                    matches += !independent;
                }
            }
        }
    }
    double run(Device &g, int method, array<double, W> &delay, int &calls, bool poison) {
        if (poison) {
            fill(answers.begin(), answers.end(), 0xffffffffu);
            g.start();
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            g.submit();
        }
        calls = 0;
        auto start = Clock::now();
        auto elapsed = [&]() {
            return chrono::duration<double, micro>(Clock::now() - start).count();
        };
        for (int w = 0; w < W;) {
            int maxReady = min(4, W - w);
            int goal = arrivals[w];
            if (method >= 2)
                goal = arrivals[w + maxReady - 1];
            if (method == 5)
                goal = min(goal, arrivals[w] + 120);
            while (elapsed() < goal)
                _mm_pause();
            double now = elapsed();
            int num = 1;
            if (method)
                while (num < maxReady && arrivals[w + num] <= now)
                    num++;
            calls++;
            auto batch = requests.data() + w * M;
            bool place = method == 4;
            if (place)
                for (int i = 0; i < num * M; i++)
                    packed[(i / M) * M + batch[i].id % M] = batch[i];
            g.start();
            g.bind();
            g.upload(1, N, place ? packed.data() : batch, 4 * M * num);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            int size = method >= 3 ? num : 1;
            vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              g.pipelines.at("p" + to_string(size)));
            vkCmdDispatch(g.cb, (M / 128) * num / size, 1, 1);
            g.readback(3, 4ull * M * num);
            g.submit();
            auto out = static_cast<const U *>(g.ptr);
            if (place)
                for (int i = 0; i < num * M; i++)
                    answers[w * M + i] = out[(i / M) * M + batch[i].id % M];
            else
                memcpy(answers.data() + w * M, out, 4ull * M * num);
            double finish = elapsed();
            for (int i = w; i < w + num; i++)
                delay[i] = finish - arrivals[i];
            w += num;
        }
        test(answers == ref, "arrival output");
        return delay.back() + arrivals.back();
    }
};
int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "usage");
    string mode = argv[1];
    bool check = mode == "check", stats = mode == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    test((argc == 2 && (stats || check)) || (argc == 3 && mode == "run"), "mode");
    Device g(1, {"p1", "p2", "p3", "p4"}, 1, stats);
    if (stats)
        return 0;
    Field d({"half", N, 16, 97381});
    auto src = d.encode({16, 16, 32, 0, 0});
    g.start();
    g.upload(0, 0, src.data(), U(src.size()));
    g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    g.submit();
    mt19937 rng(89173 + (check ? 0 : stoul(argv[2])));
    auto order = scenes;
    shuffle(order.begin(), order.end(), rng);
    if (check)
        cout << "case,matches,ordered,sum\n";
    else
        cout << "case,round,method,us,calls,q0,q1,q2,q3,q4,q5,q6,q7\n";
    cout << setprecision(12);
    vector<int> policy{0, 1, 2, 3, 4, 5};
    for (auto s : order) {
        Series seq(s, d);
        array<double, W> latency;
        int calls;
        if (!check)
            for (int k = 0; k < 16; k++)
                seq.run(g, 2, latency, calls, false);
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(policy.begin(), policy.end(), rng);
            for (auto m : policy) {
                double us = seq.run(g, m, latency, calls, check);
                if (!check && r >= 0) {
                    cout << s << "," << r << "," << paths55[m] << "," << us << "," << calls;
                    for (auto v : latency)
                        cout << "," << v;
                    cout << "\n";
                }
            }
        }
        if (check)
            cout << s << "," << seq.matches << "," << seq.ordered << ","
                 << accumulate(seq.ref.begin(), seq.ref.end(), 0ull) << "\n";
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
