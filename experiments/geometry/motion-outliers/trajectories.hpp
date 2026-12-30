#pragma once
#include "../motion-expiry/motion.hpp"
#include <numeric>

struct Trace {
    string name;
    int fast;
    bool dense = false, movingGroup = false, jumps = false;
    Scenario scenario() const {
        return {name.c_str(), dense ? 240 : 768, fast ? 11 : 4, jumps ? 11 : 0, 3};
    }
};
const vector<Trace> traces = {{"convoy", 0},
                              {"one", 1},
                              {"four", 4},
                              {"sixteen", 16},
                              {"sixtyFour", 64},
                              {"allFast", N},
                              {"rolling", 16, false, true},
                              {"dense", 4, true},
                              {"jump", 0, false, false, true},
                              {"rollingJump", 16, false, true, true}};

// The first six cases reproduce the original sparse convoy and substitute
// selected local paths from its fast control. The others use a fresh stream.
vector<Frame> motion(Trace trace) {
    const Scenario s = trace.scenario();
    auto items = generate(tests[5]);
    if (!trace.dense && !trace.movingGroup && !trace.jumps) {
        auto fast = generate(tests[2]);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < trace.fast; i++) {
                items[t].x[i] = fast[t].x[i] + 3 * t;
                items[t].y[i] = fast[t].y[i];
                items[t].z[i] = fast[t].z[i];
            }
    } else {
        mt19937 rng(300614);
        Frame p{}, v{};
        for (int t = 0; t < T; t++) {
            bool jump = s.reset && t && t % s.reset == 0;
            int block = trace.movingGroup ? t / 16 : 0;
            for (int i = 0; i < N; i++) {
                bool fast = (i + N - block * trace.fast) % N < trace.fast;
                int speed = fast ? 8 : 1;
                auto move = [&](int &x, int &u) {
                    if (!t)
                        x = int(rng() % s.side);
                    if (!t || (t + i) % 17 == 0 || (trace.movingGroup && t % 16 == 0))
                        u = int(rng() % (2 * speed + 1)) - speed;
                    if (x + u < 0 || x + u >= s.side)
                        u = -u;
                    x += u;
                };
                move(p.x[i], v.x[i]);
                move(p.y[i], v.y[i]);
                move(p.z[i], v.z[i]);
            }
            if (jump) {
                int a = 13 * t % N, b = (a + 1) % N;
                p.x[a] = p.x[b] = (p.x[a] + s.side / 2) % s.side;
                p.y[b] = p.y[a];
                p.z[b] = p.z[a];
            }
            items[t] = p;
            items[t].reset = !t || jump;
            for (int &x : items[t].x)
                x += s.drift * t;
        }
    }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < N; i++) {
            auto &a = items[t];
            if (a.x[i] < 3 * t || a.x[i] >= 3 * t + s.side || a.y[i] < 0 || a.y[i] >= s.side ||
                a.z[i] < 0 || a.z[i] >= s.side)
                throw runtime_error("position bounds");
            if (t && !a.reset) {
                auto &b = items[t - 1];
                if (max({abs(a.x[i] - b.x[i]), abs(a.y[i] - b.y[i]), abs(a.z[i] - b.z[i])}) > s.speed)
                    throw runtime_error("unannounced motion");
            }
            if (t && a.reset && distanceMax(a, 13 * t % N, (13 * t + 1) % N) > width)
                throw runtime_error("missing forced contact");
        }
    return items;
}

struct Counts : Stats {
    int64_t outliers = 0, reinsert = 0, crossings = 0, nodeChecks = 0;
    int maxOutliers = 0, peakReinsert = 0;
};

using Axis = array<int, N>;
__m256i load8(const Axis &v, int i) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&v[i]));
}
int mean(const Axis &p, const Axis *reference = nullptr) {
    static_assert(N % 8 == 0);
    auto sum = _mm256_setzero_si256();
    for (int j = 0; j < N; j += 8) {
        auto v = load8(p, j);
        if (reference)
            v = _mm256_sub_epi32(v, load8(*reference, j));
        sum = _mm256_add_epi32(sum, v);
    }
    auto lo = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    int total = _mm_cvtsi128_si32(lo);
    return (total + (total < 0 ? -N / 2 : N / 2)) / N;
}

struct Trimmed {
    vector<int> out;
    array<unsigned char, N> excluded{};
    void clear() {
        for (int i : out)
            excluded[i] = 0;
        out.clear();
    }
    bool classify(const Frame &f, const Frame &anchor, int h, int limit) {
        clear();
        auto x = _mm256_set1_epi32(mean(f.x, &anchor.x));
        auto y = _mm256_set1_epi32(mean(f.y, &anchor.y));
        auto z = _mm256_set1_epi32(mean(f.z, &anchor.z));
        auto radius = _mm256_set1_epi32(h);
        for (int i = 0; i < N; i += 8) {
            auto resid = [&](const Axis &p, const Axis &a, __m256i v) {
                return _mm256_abs_epi32(
                    _mm256_sub_epi32(_mm256_sub_epi32(load8(p, i), load8(a, i)), v));
            };
            auto d =
                _mm256_max_epi32(resid(f.x, anchor.x, x),
                                 _mm256_max_epi32(resid(f.y, anchor.y, y), resid(f.z, anchor.z, z)));
            unsigned long mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(d, radius)));
            while (mask) {
                unsigned long b;
                _BitScanForward(&b, mask);
                out.push_back(i + b);
                excluded[i + b] = 1;
                mask &= mask - 1;
                if (int(out.size()) > limit)
                    return false;
            }
        }
        return true;
    }
    void tick(Workspace &grid, const Frame &f, Scenario scene, int t, int h, int limit, Counts &c) {
        if (!t || !classify(f, grid.anchor, h, limit)) {
            // Reuse the same builder and force a fresh set of candidate pairs.
            Frame copy = f;
            copy.reset = true;
            grid.grid(copy, scene, 1, t, c, 2 * h, false, true);
            return;
        }
        c.outliers += out.size();
        c.maxOutliers = max(c.maxOutliers, int(out.size()));
        c.tests += grid.candidates.size() + N * out.size();
        for (Pair p : grid.candidates) {
            int i = p >> 10, j = p & 1023;
            if (!excluded[i] && !excluded[j] && distanceMax(f, i, j) <= width)
                grid.output.push_back(p);
        }
        auto bound = _mm256_set1_epi32(width + 1);
        for (int i : out)
            for (int j = 0; j < N; j += 8) {
                auto d = [&](const Axis &v) {
                    return _mm256_abs_epi32(_mm256_sub_epi32(_mm256_set1_epi32(v[i]), load8(v, j)));
                };
                auto dist = _mm256_max_epi32(d(f.x), _mm256_max_epi32(d(f.y), d(f.z)));
                unsigned long mask =
                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(bound, dist)));
                while (mask) {
                    unsigned long b;
                    _BitScanForward(&b, mask);
                    int k = j + b;
                    if (i > k || !excluded[k])
                        grid.output.push_back(key(max(i, k), min(i, k)));
                    mask &= mask - 1;
                }
            }
    }
};
