#include "../../hardware/shadow-updates/stream.hpp"

const vector<string> motions = {"still", "slow", "fast"};
const vector<string> methods = {"direct", "directU", "prefix", "prefixU",
                                "bits",   "bitsU",   "cache",  "cacheU"};
const vector<string> scopes = {"first", "build8", "ready8"};
const vector<string> surfaces = {"ramp", "mixed", "rough"};

struct Rect {
    int x, y, w, h, dx, dy, z, dz;
    U geom() const { return U(x + 128) | (U(y + 128) << 8) | (U(w) << 16) | (U(h) << 24); }
    U motion() const { return U(dx + 16) | (U(dy + 16) << 8) | (U(z + 16) << 16) | (U(dz + 4) << 24); }
    bool covers(int u, int v, int t) const {
        int depth = z + t * dz;
        int a = u - depth - (x + t * dx), b = v + depth - (y + t * dy);
        return a >= 0 && a < w && b >= 0 && b < h;
    }
    // Count centers strictly before each original edge independently.
    U key(int t) const {
        int a = x + t * dx + z + t * dz, b = y + t * dy - z - t * dz;
        U k = 0;
        for (int c = 4; c < 64; c += 8)
            k += (c < a) + 16 * (c < b) + 256 * (c < a + w) + 4096 * (c < b + h);
        return k;
    }
};

struct Experiment {
    Stream s;
    string scene;
    vector<U> audit;
    U overlaps = 0, departures = 0, arrivals = 0, invalidations = 0, falseInvalidations = 0;
    Experiment(string name) : s(name == "rough"), scene(name) {
        s.inputs.resize(flags + 4 * N);
        if (name == "mixed") {
            const int bump[8] = {-46, -24, 12, 34, 0, 0, 0, -24};
            for (U q = 0; q < N * batches; q++)
                s.inputs[addr(q, 3)] += bump[(q % N + q / N) % 8];
        }
    }
    void prepare(Device &g, U mode, bool check) {
        mt19937 rng(250173);
        auto create = [&]() {
            int speed = mode == 0 ? 0 : mode == 1 ? 1 : 8;
            int x = int(rng() % 93) - 32, y = int(rng() % 93) - 32;
            int w = 8 + int(rng() % 61), h = 8 + int(rng() % 61);
            int dx = (int(rng() % 3) - 1) * speed, dy = (int(rng() % 3) - 1) * speed;
            int z = int(rng() % 13) - 6, dz = (int(rng() % 3) - 1) * (mode == 2);
            return Rect{x, y, w, h, dx, dy, z, dz};
        };
        if (check) {
            s.truth.resize(N * batches);
            audit.resize(N * batches);
        }
        overlaps = departures = arrivals = invalidations = falseInvalidations = 0;
        for (U id = 0; id < N; id++) {
            Rect a = create(), b = create();
            U k = flags + addr(id, 4);
            s.inputs[k] = int(a.geom());
            s.inputs[k + 32] = int(a.motion());
            s.inputs[k + 64] = int(b.geom());
            s.inputs[k + 96] = int(b.motion());
            if (!check)
                continue;
            uint64_t oldA = 0, oldB = 0;
            U oldKey = 0;
            for (int t = 0; t < int(batches); t++) {
                U q = t * N + id, r = addr(q, 3);
                U total = 0, open = 0, deep = 0;
                uint64_t maskA = 0, maskB = 0;
                const int w[8] = {1, 2, 3, 4, 4, 3, 2, 1};
                for (int j = 0; j < 64; j++) {
                    int x = j % 8, y = j / 8, u = 8 * x + 4, v = 8 * y + 4;
                    bool hitA = a.covers(u, v, t), hitB = b.covers(u, v, t);
                    const int weight = w[x] * w[y];
                    int64_t d = int64_t(s.flat[64 * id + j]) - (hitB ? 48 : hitA ? 24 : 0);
                    int64_t z = int64_t(s.inputs[r]) + x * int64_t(s.inputs[r + 32]) +
                                y * int64_t(s.inputs[r + 64]);
                    total += (d >= z) * weight;
                    open += (!hitA && !hitB) * weight;
                    deep += hitB * weight;
                    maskA |= uint64_t(hitA) << j;
                    maskB |= uint64_t(hitB) << j;
                }
                U key = a.key(t) | (b.key(t) << 16);
                bool valid = t > 0 && oldKey == key;
                bool same = maskA == oldA && maskB == oldB;
                test(!valid || same, "Missed a coverage change");
                overlaps += bool(maskA & maskB);
                if (t) {
                    departures += bool((oldA | oldB) & ~(maskA | maskB));
                    arrivals += bool((maskA | maskB) & ~(oldA | oldB));
                    invalidations += !valid;
                    falseInvalidations += (!valid && same);
                }
                audit[q] = (open << 9) | (deep << 18) | (U(valid) << 27);
                s.truth[q] = total;
                oldA = maskA;
                oldB = maskB;
                oldKey = key;
            }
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

    double run(Device &g, U mode, U m, U window, bool check, bool diagnostics = false) {
        U count = window == 0 ? 1 : batches;
        bool create = m >= 2 && window != 2;
        bool cache = m >= 6;
        string kernel = methods[m] + (diagnostics ? "Check" : "");
        g.start();
        g.bind();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, count * g.bytes, 0xcacacacau);
            if (create)
                vkCmdFillBuffer(g.cb, g.bufs[2].id, 0, 4 * g.bytes, 0xbadbadbau);
            if (cache)
                vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 2 * g.bytes, 0x0u);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        }
        g.beginTime();
        if (create) {
            g.dispatch("build");
            g.sync();
        }
        for (U i = 0; i < count; i++) {
            if (cache && i)
                g.sync();
            g.dispatch(kernel, i);
        }
        g.endTime();
        if (check)
            g.readback(3, count * g.bytes);
        g.submit();
        if (check) {
            const U *out = static_cast<U *>(g.ptr);
            if (diagnostics) {
                U resolved = 0, partial = 0, groups = 0, hits = 0;
                for (U q = 0; q < count * N; q++) {
                    U payload = audit[q] & (cache ? ~0u : ~(1u << 27));
                    test((out[q] & ~511u) == payload, "Coverage weight or valid flag");
                    hits += (out[q] >> 27) & 1u;
                    int early = int(out[q] & 511u) - 1;
                    if (early >= 0) {
                        test(early == s.truth[q], "False early classification");
                        resolved++;
                        partial += early > 0 && early < 400;
                    }
                }
                for (U q = 0; q < count * N; q += 32) {
                    bool any = false;
                    for (U i = q; i < q + 32; i++)
                        any |= (out[i] & 511u) == 0;
                    groups += any;
                }
                cout << scene << "," << motions[mode] << "," << methods[m] << "," << count * N << ","
                     << resolved << "," << partial << "," << groups << "," << overlaps << ","
                     << arrivals << "," << departures << "," << invalidations << ","
                     << falseInvalidations << "," << hits << "\n";
            } else if (memcmp(out, s.truth.data(), count * g.bytes))
                throw runtime_error("Wrong output " + scene + " " + kernel);
        }
        return g.elapsed();
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "Use check, stats, run seed");
    string task = argv[1];
    bool stats = task == "stats", check = task == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && task == "run"), "Invalid mode");
    vector<string> files = {"build"};
    for (U m = 0; m < methods.size(); m++) {
        files.push_back(methods[m]);
        if (m >= 2 && !(m & 1))
            files.push_back(methods[m] + "Check");
    }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(10, files, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "surface,motion,method,queries,resolved,partial,groups,overlap,enter,leave,"
                "invalidations,conservative,hits\n";
    else
        cout << setprecision(10) << "surface,motion,scope,round,method,total_us\n";
    mt19937 random(check ? 0 : stoul(argv[2]));
    vector<string> order = surfaces;
    vector<U> modes = {0, 1, 2};
    vector<pair<U, U>> variants;
    for (U m = 0; m < methods.size(); m++)
        for (U w = 0; w < scopes.size(); w++)
            variants.push_back({m, w});
    shuffle(order.begin(), order.end(), random);
    for (auto name : order) {
        Experiment e(name);
        shuffle(modes.begin(), modes.end(), random);
        for (auto mode : modes) {
            e.prepare(g, mode, check);
            if (check)
                for (U m = 2; m < methods.size(); m += 2)
                    e.run(g, mode, m, 2, true, true);
            for (int r = check ? 0 : -2; r < (check ? 1 : 9); r++) {
                shuffle(variants.begin(), variants.end(), random);
                for (auto [m, w] : variants) {
                    double t = e.run(g, mode, m, w, check);
                    if (!check && r >= 0)
                        cout << name << "," << motions[mode] << "," << scopes[w] << "," << r << ","
                             << methods[m] << "," << t << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
