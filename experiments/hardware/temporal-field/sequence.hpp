#pragma once
#include "../shadow-reuse/device.hpp"
#include <cmath>
#include <numeric>

namespace lighting {
constexpr U P = 65536, F = 8, M = P * F;
struct Pixel {
    U pos, material;
};
struct Lamp {
    float x, y, r, g;
};
static_assert(sizeof(Pixel) == 8 && sizeof(Lamp) == 16);
struct XY {
    int x, y;
};
XY unpack(U key) { return {int(key & 65535) - 32768, int(key >> 16) - 32768}; }
U pack(int x, int y) {
    test(abs(x) <= 16000 && abs(y) <= 16000, "position range");
    return U(x + 32768) | (U(y + 32768) << 16);
}
U detail(U i, U t, U mask, bool reset) {
    U x = i & 255, y = i >> 8;
    // Keep full-resolution texture and moving normal detail in all methods.
    return ((x + 13 * t) & 255) | (((y + 5 * t) & 255) << 8) |
           ((96 + ((x * 17 + y * 13) & 159)) << 16) | (mask << 24) | (U(reset) << 31);
}
Lamp lamp(mt19937 &rng) {
    auto coord = [&]() { return (int(rng() % 8193) - 4096) / 4096.f; };
    auto intensity = [&]() { return (1 + (rng() % 16)) / 16.f; };
    return {coord(), coord(), intensity(), intensity()};
}
struct FrameData {
    string name;
    U L;
    vector<Pixel> input = vector<Pixel>(M);
    vector<Lamp> lights;
    vector<array<double, 4>> ref = vector<array<double, 4>>(M);
    vector<float> base = vector<float>(M * 4);
    double stale = 0;
    explicit FrameData(string s, U n) : name(s), L(n), lights(n * F) {}
    void reference() {
        // No splitting, caching, gradient math or precomputed translation.
        for (U i = 0; i < P; i++) {
            double old[3]{};
            for (U t = 0; t < F; t++) {
                U j = t * P + i, m = input[j].material;
                auto v = unpack(input[j].pos);
                double field[3]{};
                for (U k = 0; k < L; k++) {
                    if (!(m & (1u << (24 + 4 * k / L))))
                        continue;
                    auto l = lights[t * L + k];
                    double x = v.x / 4096. - l.x, y = v.y / 4096. - l.y;
                    double w = 1. / (1 + x * x + y * y);
                    field[0] += w * l.r;
                    field[1] += w * l.g;
                    field[2] += w;
                }
                double a = (int(m & 255) - 128) / 128., b = (int((m >> 8) & 255) - 128) / 128.;
                double zz = max(0., 1. - a * a - b * b), spec = pow(zz, 16.);
                double gain = sqrt(zz) * ((m >> 16) & 255) / 255.;
                ref[j][3] = spec;
                for (U c = 0; c < 3; c++) {
                    if (!t)
                        old[c] = field[c];
                    stale = max(stale, gain * abs(field[c] - old[c]) / L);
                    ref[j][c] = gain * field[c] / L + spec / 4;
                }
            }
        }
    }
    void upload(Device &g) {
        g.start();
        g.upload(0, 0, input.data(), 2 * M);
        g.upload(1, 2 * M, lights.data(), U(lights.size() * 4));
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    void compare(const float *data, bool exact, bool match, double &rgb, double &sharp) const {
        if (match)
            test(!memcmp(data, base.data(), M * 16), "direct FP32 mismatch");
        for (U j = 0; j < M; j++) {
            for (U c = 0; c < 3; c++) {
                auto e = abs(data[j * 4 + c] - ref[j][c]);
                if (!(e <= (exact ? 2.e-6 : 1. / 1024)))
                    throw runtime_error("RGB error at " + to_string(j));
                rgb = max(rgb, e);
            }
            auto e = abs(data[4 * j + 3] - ref[j][3]);
            test(e <= 1.e-6 && data[4 * j + 3] == base[4 * j + 3], "highlight");
            sharp = max(sharp, e);
        }
    }
};
void launch(Device &g, const string &kernel, U groups) {
    vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(kernel));
    vkCmdDispatch(g.cb, groups, 1, 1);
}
void trace(const U *decisions, const vector<U> &expect) {
    U count = 0, empty32 = 0, empty128 = 0, word = 0, tile = 0;
    for (U j = 0; j < M; j++) {
        U mask = decisions[64 + j];
        if (mask != expect[j])
            throw runtime_error("decision at " + to_string(j) + " got " + to_string(mask) +
                                " expected " + to_string(expect[j]));
        count += __popcnt(mask);
        word |= mask;
        tile |= mask;
        if ((j & 31) == 31) {
            empty32 += !word;
            word = 0;
        }
        if ((j & 127) == 127) {
            empty128 += !tile;
            tile = 0;
        }
    }
    cout << "," << count << "," << empty32 << "," << empty128 << "\n";
}

// The measured interval includes every dispatch, history write and dependency.
// A trace flag only writes extra data during the separate verification pass.
template <class Scene>
int run(int argc, char **argv, vector<string> cases, vector<string> methods,
        vector<string> shaders) try {
    test(argc >= 2, "command");
    string cmd = argv[1];
    bool check = cmd == "check", stats = cmd == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, shaders, 1, stats, {}, false, {8 * M, 65536, 4 * (M + 64), 16 * M, 16 * M, 64 * P});
    if (stats)
        return 0;
    cout << setprecision(12)
         << (check ? "case,method,lights,pixels,rgb,highlight,stale,refresh_groups,reused32,"
                     "reused128\n"
#ifdef CONTROLLED
                   : "case,round,method,us,ms\n");
#else
                   : "case,round,method,us\n");
#endif
    mt19937 rng(244543 + (check ? 0 : stoul(argv[2])));
    shuffle(cases.begin(), cases.end(), rng);
    auto jobs = methods;
    for (auto &s : cases) {
        Scene d(s);
        d.reference();
        d.upload(g);
        auto trial = [&](const string &m, bool capture) {
            bool report = check && !capture;
            g.start();
            if (report) {
                for (int b : {2, 3, 5})
                    vkCmdFillBuffer(g.cb, g.bufs[b].id, 0, VK_WHOLE_SIZE, 0xffffffffu);
                g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
            g.beginTime();
            d.dispatch(g, m, report);
            g.endTime();
            g.readback(3, 16 * M);
            g.submit();
            double elapsed = g.elapsed(), rgb = 0, sharp = 0;
            if (capture)
                memcpy(d.base.data(), g.ptr, 16 * M);
            d.compare(static_cast<const float *>(g.ptr), d.exact(m), d.identical(m), rgb, sharp);
            if (report) {
                g.start();
                g.readback(2, 4 * (M + 64));
                g.submit();
                cout << s << "," << m << "," << d.L << "," << M << "," << rgb << "," << sharp << ","
                     << d.stale;
                trace(static_cast<const U *>(g.ptr), d.expected(m));
            }
            return elapsed;
        };
        trial("direct", true);
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (auto &m : jobs) {
#ifdef CONTROLLED
                // Keep the same shader inputs and timing boundaries. A separate
                // submission of direct work conditions the device before timing.
                if (!check) {
                    g.start();
                    for (int k = 0; k < 12; k++) {
                        if (k) g.sync();
                        d.dispatch(g, "direct", false);
                    }
                    g.submit();
                }
#endif
                double us = trial(m, false);
                if (!check && r >= 0) {
                    cout << s << "," << r << "," << m << "," << us;
#ifdef CONTROLLED
                    cout << "," << chrono::duration_cast<chrono::milliseconds>(
                        chrono::system_clock::now().time_since_epoch()).count();
#endif
                    cout << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
} // namespace lighting
