// Integer AABB overlap at discrete ticks. Compare expiration per pair with
// a shared expiration for a whole grid of expanded candidate bounds.
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdint>
#include <immintrin.h>
#include <intrin.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
constexpr int N = 640, T = 128, width = 24;
static_assert(N < 1024);
struct Scenario {
    const char *name;
    int side, speed, reset, drift = 0;
};
constexpr Scenario tests[] = {{"sparse", 32 * width, 1, 0},     {"dense", 10 * width, 1, 0},
                              {"fast", 32 * width, 8, 0},       {"teleport", 32 * width, 1, 11},
                              {"stationary", 32 * width, 0, 0}, {"convoy", 32 * width, 4, 0, 3}};
struct Frame {
    array<int, N> x, y, z;
    bool reset;
};
int distanceMax(const Frame &a, int i, int j) {
    return max(abs(a.x[i] - a.x[j]), max(abs(a.y[i] - a.y[j]), abs(a.z[i] - a.z[j])));
}
using Pair = uint32_t;
Pair key(int i, int j) {
    return Pair(i * 1024 + j);
}
using Pairs = vector<Pair>;
vector<Frame> generate(Scenario s) {
    mt19937 r(60763);
    vector<Frame> frames(T);
    Frame v{};
    int localSpeed = s.speed - s.drift;
    for (int t = 0; t < T; t++) {
        auto &a = frames[t];
        a.reset = t == 0 || (s.reset > 0 && t % s.reset == 0);
        if (t)
            a = Frame{frames[t - 1].x, frames[t - 1].y, frames[t - 1].z, a.reset};
        for (int i = 0; i < N; i++) {
            auto move = [&](int &p, int &u) {
                if (!t)
                    p = int(r() % s.side);
                if (!t || (t + i) % 17 == 0)
                    u = int(r() % (2 * localSpeed + 1)) - localSpeed;
                if (p + u < 0 || p + u >= s.side)
                    u = -u;
                p += u;
            };
            move(a.x[i], v.x[i]);
            move(a.y[i], v.y[i]);
            move(a.z[i], v.z[i]);
        }
        if (t && a.reset) {
            int i = (13 * t) % N;
            a.x[i] = (a.x[i] + s.side / 2) % s.side;
            // Deliberately force a contact at the destination.
            int j = (i + 1) % N;
            a.x[j] = a.x[i];
            a.y[j] = a.y[i];
            a.z[j] = a.z[i];
        }
    }
    for (int t = 0; t < T; ++t) {
        auto &a = frames[t];
        for (int &x : a.x)
            x += t * s.drift;
        if (t && !a.reset)
            for (int i = 0; i < N; i++) {
                auto &b = frames[t - 1];
                if (max({abs(a.x[i] - b.x[i]), abs(a.y[i] - b.y[i]), abs(a.z[i] - b.z[i])}) > s.speed)
                    throw runtime_error("unannounced motion");
            }
    }
    return frames;
}
Pairs oracle(const Frame &a) {
    Pairs out;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < i; j++) {
            auto overlap = [&](const auto &p) {
                return p[i] - 12 <= p[j] + 12 && p[i] + 12 >= p[j] - 12;
            };
            if (overlap(a.x) && overlap(a.y) && overlap(a.z))
                out.push_back(key(i, j));
        }
    return out;
}
void avx(const Frame &f, Pairs &out) {
    auto threshold = _mm256_set1_epi32(width + 1);
    for (int i = 1; i < N; i++) {
        int j = 0;
        for (; j + 8 <= i; j += 8) {
            auto delta = [&](const auto &p) {
                auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&p[j]));
                return _mm256_abs_epi32(_mm256_sub_epi32(_mm256_set1_epi32(p[i]), b));
            };
            auto d = _mm256_max_epi32(delta(f.x), _mm256_max_epi32(delta(f.y), delta(f.z)));
            unsigned long m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(threshold, d)));
            while (m) {
                unsigned long k;
                _BitScanForward(&k, m);
                out.push_back(key(i, j + k));
                m &= m - 1;
            }
        }
        for (; j < i; j++)
            if (distanceMax(f, i, j) <= width)
                out.push_back(key(i, j));
    }
}
struct Stats {
    int64_t tests = 0, contacts = 0, builds = 0;
    size_t maxPending = 0;
};
struct Workspace {
    vector<int> heads;
    array<int, N> next;
    Pairs candidates, output;
    vector<Pairs> due = vector<Pairs>(T);
    size_t pending = 0;
    Frame anchor{};
    int expiry = 0;
    void reset() {
        for (auto &v : due)
            v.clear();
        candidates.clear();
        pending = 0;
        expiry = 0;
    }
    // The sum of the two largest movements bounds relative motion for every pair.
    int displacement(const Frame &f) const {
        int a = 0, b = 0;
        for (int i = 0; i < N; ++i) {
            int r = max(abs(f.x[i] - anchor.x[i]),
                        max(abs(f.y[i] - anchor.y[i]), abs(f.z[i] - anchor.z[i])));
            b = max(b, min(a, r));
            a = max(a, r);
        }
        return a + b;
    }
    // Maximum change in any pair offset along any axis. Uniform translation cancels.
    int span(const Frame &f) const {
        static_assert(N % 8 == 0);
        auto extent = [](const auto &a, const auto &b) {
            __m256i lo = _mm256_set1_epi32(INT_MAX), hi = _mm256_set1_epi32(INT_MIN);
            for (int i = 0; i < N; i += 8) {
                auto v = _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(&a[i])),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&b[i])));
                lo = _mm256_min_epi32(lo, v);
                hi = _mm256_max_epi32(hi, v);
            }
            int lower[8], upper[8];
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(lower), lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(upper), hi);
            return *max_element(upper, upper + 8) - *min_element(lower, lower + 8);
        };
        return max(extent(f.x, anchor.x), max(extent(f.y, anchor.y), extent(f.z, anchor.z)));
    }
    void grid(const Frame &f, Scenario s, int k, int t, Stats &stat, int skin, bool skip,
              bool relative) {
        bool build = f.reset || (!skin && t >= expiry);
        if (skin && (f.reset || t >= expiry)) {
            int travel = f.reset ? 0 : relative ? span(f) : displacement(f);
            build = f.reset || travel > skin;
            if (build) {
                anchor = f;
                travel = 0;
            }
            // Until this tick the sum cannot exceed the padding, even if two
            // different objects take over as the fastest movers.
            expiry = t + (!skip ? 1 : s.speed == 0 ? T : (skin - travel) / (2 * s.speed) + 1);
        }
        if (build) {
            if (!skin)
                expiry = t + k;
            ++stat.builds;
            int range = width + (skin ? skin : 2 * s.speed * (k - 1));
            int side = (s.side + s.drift * (T - 1) + range - 1) / range + 2;
            heads.assign(side * side * side, -1);
            candidates.clear();
            for (int i = 0; i < N; i++) {
                int slot =
                    (1 + f.x[i] / range) + side * (1 + f.y[i] / range + side * (1 + f.z[i] / range));
                for (int z = -1; z <= 1; z++)
                    for (int y = -1; y <= 1; y++)
                        for (int x = -1; x <= 1; x++) {
                            for (int j = heads[slot + x + side * (y + side * z)]; j >= 0; j = next[j]) {
                                ++stat.tests;
                                int d = distanceMax(f, i, j);
                                if (d <= width)
                                    output.push_back(key(i, j));
                                if ((skin || k > 1) && d <= range)
                                    candidates.push_back(key(i, j));
                            }
                        }
                next[i] = heads[slot];
                heads[slot] = i;
            }
            stat.maxPending = max(stat.maxPending, candidates.size());
        } else {
            stat.tests += candidates.size();
            for (Pair p : candidates)
                if (distanceMax(f, p >> 10, p & 1023) <= width)
                    output.push_back(p);
        }
    }
    void events(const Frame &f, Scenario s, int t, Stats &stat) {
        auto check = [&](Pair p) {
            ++stat.tests;
            int gap = distanceMax(f, p >> 10, p & 1023) - width;
            if (gap <= 0)
                output.push_back(p);
            // Integer ceil. Test again at equality. Persist an active contact
            // for one tick only, because the output is a per-tick pair list.
            int wait = gap <= 0 ? 1 : s.speed == 0 ? T : (gap + 2 * s.speed - 1) / (2 * s.speed);
            if (t + wait < T) {
                due[t + wait].push_back(p);
                ++pending;
            }
        };
        if (f.reset) {
            reset();
            ++stat.builds;
            for (int i = 0; i < N; i++)
                for (int j = 0; j < i; j++)
                    check(key(i, j));
        } else {
            pending -= due[t].size();
            for (Pair p : due[t])
                check(p);
            due[t].clear();
        }
        stat.maxPending = max(stat.maxPending, pending);
    }
};
const vector<string> names = {"avx2",   "events", "grid",  "grid2",  "grid4",  "grid8",
                              "grid16", "grid32", "skin8", "skin16", "skin32", "skip8",
                              "skip16", "skip32", "span8", "span16", "span32"};
int main(int argc, char **argv) try {
    int rounds = argc == 2 ? stoi(argv[1]) : 7;
    if (rounds < 1)
        throw runtime_error("Expected positive rounds");
    cout << "scene,round,method,total_us,tick_p95_us,peak_us,tests,contacts,builds,max_pending\n";
    for (auto s : tests) {
        auto frames = generate(s);
        vector<Pairs> truth;
        for (const auto &f : frames)
            truth.push_back(oracle(f));
        if (s.drift) {
            auto sparse = generate(tests[0]);
            for (int t = 0; t < T; ++t)
                if (oracle(sparse[t]) != truth[t])
                    throw runtime_error("Translation changed contacts");
        }
        vector<Workspace> workers(names.size());
        mt19937 rng(881);
        vector<int> order;
        for (int k = 0; k < int(names.size()); k++)
            order.push_back(k);
        for (int round = -2; round < rounds; round++) {
            shuffle(order.begin(), order.end(), rng);
            for (auto m : order) {
                auto &w = workers[m];
                int k = m >= 2 && m < 8 ? 1 << (m - 2) : 1;
                int skin = m >= 8 ? 8 << ((m - 8) % 3) : 0;
                Stats stat;
                array<double, T> ticks;
                auto start = Clock::now();
                w.reset();
                for (int t = 0; t < T; t++) {
                    auto before = Clock::now();
                    auto &f = frames[t];
                    w.output.clear();
                    if (m == 0) {
                        avx(f, w.output);
                        stat.tests += N * (N - 1) / 2;
                    } else if (m == 1)
                        w.events(f, s, t, stat);
                    else
                        w.grid(f, s, k, t, stat, skin, m >= 11, m >= 14);
                    stat.contacts += w.output.size();
                    if (round == -2) {
                        sort(w.output.begin(), w.output.end());
                        if (w.output != truth[t])
                            throw runtime_error("Mismatched pair list");
                    }
                    ticks[t] = chrono::duration<double, micro>(Clock::now() - before).count();
                }
                auto total = chrono::duration<double, micro>(Clock::now() - start).count();
                sort(ticks.begin(), ticks.end());
                if (round >= 0)
                    cout << s.name << "," << round << "," << names[m] << "," << total << ","
                         << ticks[(95 * T + 99) / 100 - 1] << "," << ticks.back() << "," << stat.tests
                         << "," << stat.contacts << "," << stat.builds << "," << stat.maxPending << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
