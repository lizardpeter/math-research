#include "../../rendering/directional-reuse/gate.hpp"
#include "../live-choice/stress.hpp"

#ifndef HOLD
#define HOLD 0
#endif
constexpr int frames = 8;
constexpr U span = 512;
#if HOLD
const vector<string> paths = {"smooth", "ripples", "cross",      "blink", "block2", "block4",
                              "early",  "late",    "smoothWave", "triad", "grain",  "pulse"};
enum Method {
    Direct,
    Corners,
    Lines,
    Known,
    Jitter,
    Jitter2,
    Jitter4,
    Jitter8,
    Pair,
    Pair2,
    Pair4,
    Pair8,
    Count
};
const vector<string> methods = {"direct",  "corners", "lines", "known", "jitter", "jitter2",
                                "jitter4", "jitter8", "pair",  "pair2", "pair4",  "pair8"};
bool pairMode(int m) { return m >= Pair; }
bool marginMode(int m) { return pairMode(m); }
bool randomStart(int) { return true; }
int sourcePhase(int m, int p) {
    if (m <= Known)
        return p;
    int stride = 1 << ((m - Jitter) % 4);
    return p - p % stride;
}
#else
const vector<string> paths = {"smooth",   "ripples",  "cross",  "blink",  "boxMix", "lineMix",
                              "fineDust", "boundary", "cover1", "shift1", "cover4", "shift4",
                              "grain",    "sparse",   "wedge",  "pulse"};
enum Method { Direct, Corners, Lines, Known, Fixed, Jitter, FixedMargin, JitterMargin, Pair, Count };
const vector<string> methods = {"direct", "corners",     "lines",        "known", "fixed",
                                "jitter", "fixedMargin", "jitterMargin", "pair"};

bool pairMode(int m) { return m == Pair; }
bool marginMode(int m) { return m >= FixedMargin; }
bool randomStart(int m) { return m != Fixed && m != FixedMargin; }
int sourcePhase(int, int p) { return p; }
#endif

vector<Input> surfaceFor(const string &name, int p) {
#if HOLD
    if (name == "block2")
        return generate((p / 2) % 2 ? "cross" : "smooth", p);
    if (name == "block4")
        return generate(p >= 4 ? "cross" : "smooth", p);
    if (name == "early")
        return generate(p >= 3 ? "cross" : "smooth", p);
    if (name == "late")
        return generate(p >= 5 ? "cross" : "smooth", p);
    if (name == "smoothWave")
        return generate(p >= 4 ? "ripples" : "smooth", p);
    if (name == "triad")
        return generate(p >= 6 ? "cross" : p >= 3 ? "ripples" : "smooth", p);
#endif
    if (find(stressPaths.begin(), stressPaths.end(), name) != stressPaths.end())
        return stressFrame(name, p);
    if (name == "blink")
        return generate(p % 2 ? "cross" : "smooth", p);
    if (name == "grain") {
        auto in = generate("smooth", p);
        mt19937 rng(177139 + p);
        for (auto &v : in)
            if (rng() % 4096 < U(2 + 3 * p))
                v.h += 27000;
        return in;
    }
    if (name == "sparse" || name == "wedge" || name == "pulse") {
        auto in = generate("smooth", p), hard = generate("cross", p);
        mt19937 rng(618789 + p);
        int cuts[] = {1, 2, 9, 26, 8, 5, 1, 23};
        for (int t = 0; t < 4096; t++) {
            int x = t % 32, y = t / 32;
            bool take = (name == "sparse")  ? (rng() % 100 < U(4 + 4 * p))
                        : (name == "wedge") ? ((x + 3 * p) % 32 < p + 2)
                                            : ((x + 3 * p + y / 16) % 32 < cuts[p]);
            if (take)
                for (int j = 0; j < 4; j++) {
                    int k = (y * 4 + j) * W + x * 32;
                    copy_n(hard.begin() + k, 32, in.begin() + k);
                }
        }
        return in;
    }
    return generate(name, p);
}

U seedOf(int launch) { return 208367u + 79999u * launch; }
U startIndex(U r, U p, U seed) {
    U key = r * 8 + p + 1;
    if (!seed) {
        U z = key * 2654435761u;
        return (z ^ (z >> 16)) & 63u;
    }
    U x = key ^ (seed * 0x9e3779b9u);
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return (x ^ (x >> 16)) & 63u;
}

struct Vote {
    int c = 0, l = 0, changed = 0;
    int route(bool margin) const {
        int box = 1395 * 64 + 299 * c, line = 1509 * 64 + 339 * l;
        return min(box, line) + (margin ? 100 * 64 : 0) >= 1570 * 64 ? 0 : (box <= line ? 1 : 2);
    }
};

Vote inspect(const Input *in, int p, U seed) {
    Vote result;
    for (int r = 0; r < 64; r++) {
        int t = startIndex(r, p, seed);
        result.changed += t != int(startIndex(r, p, 0));
        int start = (r / 8 * 64 + t / 4 * 4) * W + r % 8 * 128 + t % 4 * 32;
        bool box[4]{}, lines[3]{};
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 32; x++) {
                int k = start + y * W + x;
                int a = x % 4, b = y;
                int group = min(a, 3 - a) + 2 * min(b, 3 - b);
                if (group && !eligible(k, in, 8, true))
                    box[group] = true;
                bool row = alongRow(k, in);
                int i = row ? a : b;
                if (i > 0 && i < 3 && !lineGate(k, in, i, row ? 1 : W, true))
                    lines[i] = true;
            }
        result.c += box[1] + box[2] + box[3];
        result.l += lines[1] + lines[2];
    }
    return result;
}

struct Stream {
    Device &g;
    vector<Input> in;
    Vote deterministic[frames], randomized[frames];
    U seed = 0;

    Stream(Device &gpu, const string &name) : g(gpu) {
        in.reserve(frames * pixels);
        for (int p = 0; p < frames; p++) {
            auto data = surfaceFor(name, p);
            deterministic[p] = inspect(data.data(), p, 0);
            in.insert(in.end(), data.begin(), data.end());
        }
        g.start();
        g.upload(0, 0, in.data(), 2 * pixels * frames);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    void setSeed(int launch) {
        seed = seedOf(launch);
        for (int p = 0; p < frames; p++)
            randomized[p] = inspect(in.data() + p * pixels, p, seed);
    }
    void bind(const string &key) {
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(key));
    }
    Vote vote(int m, int p) {
        return randomStart(m) ? randomized[sourcePhase(m, p)] : deterministic[p];
    }
    void dispatch(int p, int m) {
        if (m <= Known) {
            int route = m == Known ? randomized[p].route(false) : m;
            g.bind(p, p + 1);
            bind(methods[route]);
            vkCmdDispatch(g.cb, route ? 32 : 64, route ? 128 : 64, 1);
            return;
        }
        int start = sourcePhase(m, p);
        if (start == p) {
            U flags = U(p) | (marginMode(m) ? 8u : 0u) | (randomStart(m) ? seed << 4 : 0u);
            g.bind(p, flags + 1);
            bind(pairMode(m) ? "probe2" : "probe");
            vkCmdDispatch(g.cb, 64, 1, 1);
            g.sync();
            bind(pairMode(m) ? "pick2" : "pick");
            vkCmdDispatch(g.cb, 1, 1, 1);
            g.barrier(g.CS, g.CS | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        }
        g.bind(p, p + 1);
        for (int i = 0; i < (pairMode(m) ? 2 : 3); i++) {
            if (i)
                g.sync();
            bind(methods[i]);
            vkCmdDispatchIndirect(g.cb, g.bufs[3].id, 4ull * (start * span + i * 3));
        }
    }
    double measure(int method, int phase, bool check) {
        // An isolated hit needs its actual prior command in place. Prepare
        // it in a separate submission. Full sequences always start cold.
        if (phase < frames && sourcePhase(method, phase) != phase) {
            g.start();
            dispatch(sourcePhase(method, phase), method);
            g.submit();
        }
        g.start();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[1].id, 0, sizeof(Output) * pixels * frames, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        if (phase == frames) {
            for (int p = 0; p < frames; p++) {
                if (p)
                    g.sync();
                dispatch(p, method);
            }
        } else
            dispatch(phase, method);
        g.endTime();
        if (check)
            g.readback(1, sizeof(Output) * pixels * frames);
        g.submit();
        return g.elapsed();
    }
    void verify(string name) {
        // Use all three fixed outputs as an independent check on routing.
        vector<vector<Output>> fixed(3, vector<Output>(frames * pixels));
        for (int m = 0; m < 3; m++) {
            measure(m, frames, true);
            memcpy(fixed[m].data(), g.ptr, sizeof(Output) * pixels * frames);
        }
        double direct[frames]{}, rgb[frames]{}, diffuse[frames]{}, gloss[frames]{};
        int reused[3][frames]{};
        for (int p = 0; p < frames; p++) {
            auto *data = in.data() + p * pixels;
            auto ref = reference(vector<Input>(data, data + pixels), 8, p);
            for (int k = 0; k < pixels; k++) {
                bool row = alongRow(k, data);
                bool use[] = {false, eligible(k, data, 8, true),
                              lineGate(k, data, row ? k % 4 : k / W % 4, row ? 1 : W, true)};
                for (int m = 0; m < 3; m++) {
                    auto &out = fixed[m][p * pixels + k];
                    test(use[m] == signbit(out.tag), "wrong fixed decision");
                    reused[m][p] += use[m];
                    double s = abs(out.tag);
                    test(isfinite(s) && s == fixed[0][p * pixels + k].tag, "gloss changed");
                    gloss[p] = max(gloss[p], abs(s - ref[k].gloss));
                    for (int ch = 0; ch < 3; ch++) {
                        double v = out.rgb[ch], w = 1 - .25 * ch;
                        test(isfinite(v), "nonfinite color");
                        rgb[p] = max(rgb[p], abs(v - ref[k].diffuse[ch] - w * ref[k].gloss));
                        if (m == 0)
                            direct[p] = max(direct[p], abs(v - ref[k].diffuse[ch] - w * s));
                        diffuse[p] = max(diffuse[p], abs(v - ref[k].diffuse[ch] - w * s));
                    }
                }
            }
            test(direct[p] <= 2e-7 && rgb[p] <= 5e-5 && diffuse[p] <= 3.2e-5 && gloss[p] <= 1.8e-5,
                 "error budget");
        }

        for (int launch = 1; launch <= 5; launch++) {
            setSeed(launch);
            for (int m = Known; m < Count; m++) {
                if (launch > 1 && !randomStart(m))
                    continue;
                measure(m, frames, true);
                const auto *out = static_cast<const Output *>(g.ptr);
                for (int p = 0; p < frames; p++) {
                    int route = vote(m, p).route(marginMode(m));
                    test(!memcmp(out + p * pixels, &fixed[route][p * pixels], sizeof(Output) * pixels),
                         "incorrect routed pixel");
                }
                if (m == Known)
                    continue;
                g.start();
                g.readback(3, span * frames * 4);
                g.submit();
                auto *ptr = static_cast<const U *>(g.ptr);
                for (int p = 0; p < frames; p++) {
                    auto v = vote(m, p);
                    auto *cmd = ptr + sourcePhase(m, p) * span;
                    test(cmd[9] == U(v.c + (pairMode(m) ? 0 : v.l * 1024)), "probe votes");
                    int mode = v.route(marginMode(m));
                    test(!pairMode(m) || mode != 2, "eliminated choice needed");
                    for (int k = 0; k < (pairMode(m) ? 2 : 3); k++) {
                        test(cmd[k * 3] == (k ? 32u : 64u) && cmd[k * 3 + 1] == (k ? 128u : 64u) &&
                                 cmd[k * 3 + 2] == U(k == mode),
                             "command extent");
                    }
                }
            }
            for (int p = 0; p < frames; p++) {
                auto a = deterministic[p], b = randomized[p];
                cout << name << "," << p << "," << launch << "," << seed << "," << a.c << "," << a.l
                     << "," << b.c << "," << b.l << "," << b.changed << "," << a.route(false) << ","
                     << b.route(false) << "," << a.route(true) << "," << b.route(true) << ","
                     << reused[1][p] << "," << reused[2][p] << "," << rgb[p] << "," << diffuse[p] << ","
                     << gloss[p] << "," << direct[p] << "\n";
            }
        }
    }
};

// Each phase has a descriptor view of disjoint input, output, votes and commands.
void views(Device &g) {
    VkDeviceSize sizes[] = {pixels * sizeof(Input), pixels * sizeof(Output), 1024, span * 4};
    for (U p = 0; p < frames; p++)
        for (U j = 0; j < 4; j++) {
            test(sizes[j] % g.prop.limits.minStorageBufferOffsetAlignment == 0, "offset alignment");
            VkDescriptorBufferInfo b{g.bufs[j].id, p * sizes[j], sizes[j]};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = g.sets[p];
            w.dstBinding = j;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &b;
            vkUpdateDescriptorSets(g.dev, 1, &w, 0, nullptr);
        }
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "use check, stats or run seed");
    string task = argv[1];
    bool check = task == "check", stats = task == "stats";
    test(((check || stats) && argc == 2) || (task == "run" && argc == 3), "arguments");

    vector<string> names = {"direct", "corners", "lines", "probe", "pick", "probe2", "pick2"};
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(44, names, frames, stats, vector<VkDeviceSize>(frames, 0), true);
    if (stats)
        return 0;
    views(g);
    cout << setprecision(10);
    if (check)
        cout << "path,phase,launch,seed,fc,fl,jc,jl,changed,fixed,jitter,fixedMargin,jitterMargin,"
                "corner_reuse,line_reuse,rgb,diffuse,gloss,direct_error\n";
    else
        cout << "path,phase,round,method,total_us\n";
    int launch = check ? 0 : stoi(argv[2]);
    test(check || (launch >= 1 && launch <= 5), "launch");
    mt19937 rng(46705 + launch + 12331 * HOLD);
    auto order = paths;
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    for (auto &path : order) {
        Stream stream(g, path);
        if (check) {
            stream.verify(path);
            continue;
        }
        stream.setSeed(launch);
        vector<int> phases = {0, 1, 2, 3, 4, 5, 6, 7, frames};
        vector<int> schedule;
        for (int m = 0; m < Count; m++)
            schedule.push_back(m);
        shuffle(phases.begin(), phases.end(), rng);
        for (auto p : phases)
            for (int round = -2; round < 7; round++) {
                shuffle(schedule.begin(), schedule.end(), rng);
                for (auto m : schedule) {
                    double t = stream.measure(m, p, false);
                    if (round >= 0)
                        cout << path << "," << p << "," << round << "," << methods[m] << "," << t
                             << "\n";
                }
            }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
