#include "device.hpp"

constexpr U maxBatches = 16;
constexpr U sizes[] = {1, 2, 3, 4, 8, 16};
struct Batch {
    vector<Receiver> rows = vector<Receiver>(N);
    vector<int> packet = vector<int>(3 * N);
};

// The conversion is part of the timed path for packedFromRows.
__declspec(noinline) void convert(const vector<Receiver> &rows, vector<int> &packet) {
    for (U i = 0; i < N; i += 32) {
        auto p = packet.data() + i * 3;
        for (U j = 0; j < 32; j++) {
            p[j] = rows[i + j].start;
            p[32 + j] = rows[i + j].x;
            p[64 + j] = rows[i + j].y;
        }
    }
}

struct Sequence {
    Data d;
    vector<Batch> batches;
    vector<int> truth;
    Sequence(Scene s, bool scattered, bool verify) : d(s, scattered, N), batches(maxBatches) {
        mt19937 rng(24017);
        for (U b = 0; b < maxBatches; b++) {
            auto &batch = batches[b];
            for (U q = 0; q < N; q++) {
                Receiver r = d.rowInputs[q];
                // Batch zero exactly replays the prior 32 MiB fixture.
                if (b)
                    r.start += int(rng() % 5) - 1;
                batch.rows[q] = r;
            }
            convert(batch.rows, batch.packet);
        }
        if (verify) {
            truth.resize(maxBatches * N);
            for (U b = 0; b < maxBatches; b++) {
                for (U q = 0; q < N; q++)
                    truth[b * N + q] = reference(q, b);
            }
            test(equal(d.answer.begin(), d.answer.end(), truth.begin()), "Batch zero mismatch");
        }
    }
    int reference(U q, U batch) const {
        Receiver r = batches[batch].rows[q];
        const int *p = d.rowDepth.data() + 64 * q;
        int answer = 0;
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
                answer +=
                    int64_t(p[8 * y + x]) >= int64_t(r.start) + int64_t(r.x) * x + int64_t(r.y) * y;
        return answer;
    }
    // A single texel crosses the comparison threshold. Both fitted corners
    // and off-plane texels must invalidate the previous proof.
    void flip(U q, U tap) {
        for (U b = 0; b < maxBatches; b++)
            test(truth[b * N + q] == 0 || truth[b * N + q] == 64, "Need a previously uniform tile");
        int sign = truth[q] == 0 ? 1 : -1;
        int delta = sign * 80;
        d.rowDepth[64 * q + tap] += delta;
        d.depth[addr(q, 64) + 32 * tap] += delta;
        for (U b = 0; b < maxBatches; b++) {
            int changed = reference(q, b);
            test(changed == truth[b * N + q] + sign, "One changed depth should flip one answer");
            truth[b * N + q] = changed;
        }
    }
};

const vector<string> cpuMethods = {"row",   "packet",         "ready",   "rebuild",
                                   "reuse", "packedFromRows", "rowProof"};
const vector<string> gpuMethods = {"full",        "wide",          "ready",        "rebuild",   "reuse",
                                   "nativeProof", "convertDirect", "convertProof", "fusedProof"};

template <class Fn> void compare(const string &name, const vector<string> &methods, int rounds, Fn run) {
    if (rounds == 0) {
        for (const auto &m : methods)
            run(m, maxBatches, true);
        cerr << name << " passed " << methods.size() << " paths x " << maxBatches << " batches x " << N
             << " queries\n";
        return;
    }
    vector<pair<string, U>> order;
    for (auto &m : methods)
        for (auto n : sizes)
            order.push_back({m, n});
    mt19937 gen(9629);
    for (int round = -2; round < rounds; round++) {
        shuffle(order.begin(), order.end(), gen);
        for (auto &[m, n] : order) {
            double t = run(m, n, false);
            if (round >= 0)
                cout << name << "," << n << "," << round << "," << m << "," << t << "\n";
        }
    }
}
void cpu(Sequence &s, const string &name, int rounds) {
    auto &d = s.d;
    vector<int> output(maxBatches * N);
    buildRows(d);
    auto run = [&](const string &m, U n, bool check) {
        bool packed = m == "packedFromRows", row = m == "row" || m == "rowProof", packet = m == "packet";
        bool ready = m == "ready", rebuild = m == "rebuild";
        if (check) {
            fill(output.begin(), output.end(), -1);
            if (!ready)
                fill_n(d.summary.begin(), 4 * N, -1);
            else
                buildRows(d);
        }
        auto start = chrono::steady_clock::now();
        if (!ready && !rebuild && m != "row" && !packet)
            buildRows(d);
        for (U b = 0; b < n; b++) {
            auto &frame = s.batches[b];
            auto dst = output.data() + b * N;
            if (rebuild)
                buildRows(d);
            if (row) {
                d.rowInputs.swap(frame.rows);
                if (m == "row")
                    rowKernel<true, false>(d, dst);
                else
                    rowKernel<true, true>(d, dst);
                d.rowInputs.swap(frame.rows);
            } else {
                if (packed)
                    convert(frame.rows, d.inputs);
                else
                    d.inputs.swap(frame.packet);
                if (packet)
                    packetKernel<0>(d, dst);
                else
                    packetKernel<2, true>(d, dst);
                if (!packed)
                    d.inputs.swap(frame.packet);
            }
        }
        auto end = chrono::steady_clock::now();
        if (check)
            test(output == s.truth, "Incorrect CPU query");
        return chrono::duration<double, micro>(end - start).count();
    };
    compare(name, cpuMethods, rounds, run);
}

void gpu(Sequence &s, Device &g, const string &name, int rounds) {
    const auto &d = s.d;
    vector<int> packed(64 * N);
    for (U i = 0; i < N; i++)
        for (U j = 0; j < 64; j++)
            packed[4 * (addr(i, 16) + 32 * (j / 4)) + j % 4] = d.rowDepth[i * 64 + j];
    vector<int> inputs(3 * N * maxBatches);
    for (U b = 0; b < maxBatches; b++)
        copy(s.batches[b].packet.begin(), s.batches[b].packet.end(), inputs.begin() + 3 * N * b);
    g.start();
    g.upload(0, 0, d.depth.data(), 64 * N);
    g.upload(5, 64 * N, packed.data(), 64 * N);
    g.upload(1, 128 * N, inputs.data(), U(inputs.size()));
    g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    g.bind();
    g.dispatch("buildWide");
    g.sync();
    g.submit();

    auto run = [&](const string &m, U n, bool check) {
        bool convertFirst = m == "convertDirect" || m == "convertProof";
        bool fused = m == "fusedProof";
        bool rebuild = m == "rebuild";
        string query = m == "full"                             ? "full"
                       : (m == "wide" || m == "convertDirect") ? "wide"
                       : m == "nativeProof"                    ? "fullPlane"
                                                               : "widePlane";
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes * n, 0xffffffffu);
            if (convertFirst || fused)
                vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, g.bytes * 64, 0x88888888u);
            vkCmdFillBuffer(g.cb, g.bufs[2].id, 0, g.bytes * 4, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            if (m == "ready") {
                g.dispatch("buildWide");
                g.sync();
            }
        }
        g.beginTime();
        if (convertFirst) {
            g.dispatch("packOnly");
            g.sync();
        }
        if (m == "reuse" || m == "convertProof") {
            g.dispatch("buildWide");
            g.sync();
        }
        if (fused) {
            g.dispatch("packBuild");
            g.sync();
        }
        if (m == "nativeProof") {
            g.dispatch("buildPlane");
            g.sync();
        }
        for (U b = 0; b < n; b++) {
            if (rebuild) {
                if (b)
                    g.sync();
                g.dispatch("buildWide");
                g.sync();
            }
            g.dispatch(query, b);
        }
        g.endTime();
        if (check)
            g.readback(3, n * g.bytes);
        g.submit();
        if (check) {
            if (memcmp(g.ptr, s.truth.data(), n * g.bytes))
                throw runtime_error("GPU answer mismatch in " + name + "/" + m);
            if (convertFirst || fused) {
                g.start();
                g.readback(5, g.bytes * 64);
                g.submit();
                test(!memcmp(g.ptr, packed.data(), 64 * g.bytes), "Depth packing changed values");
            }
        }
        return g.elapsed();
    };
    compare(name, gpuMethods, rounds, run);
}
int main(int argc, char **argv) try {
    test(argc == 3, "Use cpu or gpu followed by number of rounds. Zero checks all results.");
    string mode = argv[1];
    int rounds = stoi(argv[2]);
    test(rounds >= 0 && (mode == "cpu" || mode == "gpu"), "Invalid arguments");
    if (rounds)
        cout << setprecision(10) << "scene,batches,round,method,total_us\n";
    auto sweep = [&](auto run) {
        for (string scene : {"scattered", "grouped", "rough"}) {
            Sequence s(scene == "rough" ? Rough : Ramp, scene == "scattered", !rounds);
            run(s, scene);
            if (!rounds && scene == "scattered") {
                for (U tap : {0, 7, 56, 29}) {
                    s.flip(1 + 32 * ((tap == 0) ? 0 : (tap == 7) ? 1 : (tap == 56) ? 2 : 3), tap);
                    run(s, "changed-" + to_string(tap));
                }
            }
        }
    };
    if (mode == "cpu") {
        cpuFeatures();
        sweep([&](Sequence &s, const string &scene) { cpu(s, scene, rounds); });
    } else {
        Device g(maxBatches, {"full", "wide", "buildWide", "widePlane", "fullPlane", "buildPlane",
                              "packOnly", "packBuild"});
        sweep([&](Sequence &s, const string &scene) { gpu(s, g, scene, rounds); });
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
