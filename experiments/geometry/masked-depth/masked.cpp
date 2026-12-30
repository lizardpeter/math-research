#include "../../hardware/shadow-updates/stream.hpp"

const vector<string> masks = {"whole", "diagonal", "bits"};
const vector<string> algorithms = {"direct", "union", "split"};
const vector<string> windows = {"first", "build8", "ready8"};
string shader(U mode, U algo, bool audit = false) {
    return "m" + to_string(mode) + to_string(algo) + to_string(int(audit));
}

void verifyModel() {
    for (int k = 0; k <= 15; ++k) {
        int n = min(k, 15 - k), triangle = n * (n + 1) / 2;
        int total = 0;
        for (int x = 0; x < 8; x++)
            for (int y = 0; y < 8; y++)
                total += x + y < k;
        test(total == (k <= 7 ? triangle : 64 - triangle), "Triangle area");
    }
    // Exercise ties and both adjacent integer values of the proof.
    for (int lo = -2; lo <= 184; lo++)
        for (int hi = lo; hi <= 184; hi++)
            for (int k = 0; k <= 64; k++) {
                int answer = lo >= (k ? 182 : 0)        ? 64
                             : hi < (k == 64 ? 168 : 0) ? 0
                             : lo >= 0 && hi < 168      ? 64 - k
                                                        : -1;
                if (answer < 0)
                    continue;
                int minimumCount = (64 - k) * (lo >= 0) + k * (lo >= 182);
                int maximumCount = (64 - k) * (hi >= 0) + k * (hi >= 168);
                test(answer == minimumCount && answer == maximumCount, "Bound rule");
            }
}

struct Experiment {
    Stream s;
    string scene;
    Experiment(string name) : s(name == "rough"), scene(name) {
        s.inputs.resize(N * 5 * batches);
        if (name == "near")
            for (U q = 0; q < N * batches; ++q)
                if ((q % 8) < 4)
                    s.inputs[addr(q, 3)] += 12;
    }
    void prepare(Device &g, U mode, bool check) {
        mt19937 random(84913);
        if (check)
            s.truth.resize(N * batches);
        for (U q = 0; q < N * batches; ++q) {
            U b = q / N, id = q % N;
            int k = 3 + int((id * 5 + 3 * b) % 9);
            U on = ((s.rank[id] + N - (b * (N / 4)) % N) % N) < N / 2;
            U first = random(), second = random();
            s.inputs[flags + q] = mode == 0 ? int(on) : mode == 1 ? k : int(first);
            s.inputs[flags + N * batches + q] = int(second);
            if (!check)
                continue;
            U r = addr(q, 3);
            int count = 0;
            for (int j = 0; j < 64; j++) {
                int x = j % 8, y = j / 8;
                bool marked = mode == 0   ? on != 0
                              : mode == 1 ? x + y < k
                                          : (((j < 32 ? first : second) >> (j % 32)) & 1) != 0;
                int64_t d = s.flat[64 * id + j];
                if (marked)
                    d -= 24 + x % 2 + y % 2;
                int64_t ref =
                    int64_t(s.inputs[r]) + x * int64_t(s.inputs[r + 32]) + y * int64_t(s.inputs[r + 64]);
                count += d >= ref;
            }
            s.truth[q] = count;
        }
        g.start();
        g.upload(0, 0, s.source.data(), 64 * N);
        g.upload(1, 64 * N, s.inputs.data(), U(s.inputs.size()));
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.bind();
        g.dispatch("build");
        g.sync();
        g.submit();
    }
    double run(Device &g, U mode, U algo, U window, bool check, bool audit = false) {
        U count = window == 0 ? 1 : batches;
        bool create = algo && window != 2;
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, count * g.bytes, 0xcacacacau);
            if (create)
                vkCmdFillBuffer(g.cb, g.bufs[2].id, 0, 4 * g.bytes, 0xbadbadbau);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        g.beginTime();
        if (create) {
            g.dispatch("build");
            g.sync();
        }
        for (U i = 0; i < count; i++)
            g.dispatch(shader(mode, algo, audit), i);
        g.endTime();
        if (check)
            g.readback(3, count * g.bytes);
        g.submit();
        if (check) {
            const int *out = static_cast<int *>(g.ptr);
            if (audit) {
                U resolved = 0, partial = 0, ambiguous = 0;
                for (U q = 0; q < N * count; q++) {
                    if (out[q] == -1)
                        continue;
                    test(out[q] == s.truth[q], "Incorrect early decision");
                    ++resolved;
                    partial += out[q] > 0 && out[q] < 64;
                }
                for (U q = 0; q < count * N; q += 32)
                    ambiguous += find(out + q, out + q + 32, -1) != out + q + 32;
                cout << scene << "," << masks[mode] << "," << algorithms[algo] << "," << count * N << ","
                     << resolved << "," << partial << "," << ambiguous << "\n";
            } else if (memcmp(out, s.truth.data(), count * g.bytes))
                throw runtime_error("Filter mismatch for " + scene + " " + shader(mode, algo));
        }
        return g.elapsed();
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "Use check, stats or run seed");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    test((argc == 2 && (stats || check)) || (task == "run" && argc == 3), "Invalid mode");
    vector<string> files = {"build"};
    for (U m = 0; m < 3; m++)
        for (U a = 0; a < 3; a++) {
            files.push_back(shader(m, a));
            if (a)
                files.push_back(shader(m, a, true));
        }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(14, files, 1, stats);
    if (stats)
        return 0;
    if (check) {
        verifyModel();
        cout << "scene,mask,method,queries,resolved,partial,groups_with_fallback\n";
    } else
        cout << setprecision(10) << "scene,mask,scope,round,method,total_us\n";
    mt19937 random(check ? 0 : stoul(argv[2]));
    vector<string> scenes = {"ramp", "near", "rough"};
    vector<U> modes = {0, 1, 2};
    vector<pair<U, U>> order;
    for (U a = 0; a < 3; a++)
        for (U w = 0; w < 3; w++)
            order.push_back({a, w});
    shuffle(scenes.begin(), scenes.end(), random);
    for (auto name : scenes) {
        Experiment exp(name);
        shuffle(modes.begin(), modes.end(), random);
        for (U mode : modes) {
            exp.prepare(g, mode, check);
            if (check)
                for (U a = 1; a <= 2; a++)
                    exp.run(g, mode, a, 2, true, true);
            for (int r = check ? 0 : -2; r < (check ? 1 : 9); r++) {
                shuffle(order.begin(), order.end(), random);
                for (auto [a, w] : order) {
                    double t = exp.run(g, mode, a, w, check);
                    if (!check && r >= 0)
                        cout << name << "," << masks[mode] << "," << windows[w] << "," << r << ","
                             << algorithms[a] << "," << t << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
