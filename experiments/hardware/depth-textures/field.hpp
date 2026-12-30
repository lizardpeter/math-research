#pragma once
#include "atlas.hpp"
#include <cmath>

struct Query {
    U x, y, raw, phase;
    int cx() const {return x & 65535;}
    int cy() const {return y & 65535;}
    int z() const {
        int bias = max(abs(int(int16_t(x >> 16))), abs(int(int16_t(y >> 16))));
        return clamp(int(raw) - bias, 0, 65536);
    }
};
static_assert(sizeof(Query) == 16);

struct Range {
    int low = 65536, high = 0;
    void add(int v) {
        low = min(low, v);
        high = max(high, v);
    }
    int proof(int z) const {
        return z <= low ? 1 : z > high ? 0 : 2;
    }
};
struct Census {
    U partial = 0, cross = 0, bleed = 0, invalid = 0, ties = 0, nearZ = 0, farZ = 0;
    U solved[2]{}, busy[2]{};
    vector<U> target;
    vector<unsigned char> route[2];
};

struct Field {
    string scene;
    U seed;
    vector<int> depth;
    vector<Query> inputs;
    vector<Range> tile, wide;
    static constexpr int W = Atlas::width;
    static constexpr U total = Atlas::total;
    int get(int x, int y) const {return depth[y * W + x];}
    static U coord(int x, int s) {return U(x) | (U(s) << 16);}

    Field(const string &name, bool checking)
        : scene(name), seed(name == "repeat" ? 109337 : 40361), depth(W * W), inputs(total) {
        mt19937 rng(seed);
        bool seam = name == "seam", rough = name == "rough", steps = name == "steps";
        auto wave = [](int p) {return abs((p & 511) - 256);};
        for (int y = 0; y < W; y++)
            for (int x = 0; x < W; x++) {
                int base = 4000 + 14000 * (x / 1024 + 2 * (y / 1024));
                int d = base + 11 * wave(x + 39) + 5 * wave(y + 105) + int(rng() % 5);
                if (rough)
                    d = int(rng() % 65537);
                else if (steps)
                    d += 7000 * (((x + 2 * y) / 57 + y / 113) & 1);
                else if (seam && ((x + 3 * y) & 15) == 0)
                    d = (y & 16) ? 0 : 65536;
                test(0 <= d && d <= 65536, "D32 bounds");
                depth[y * W + x] = d;
            }

        for (U i = 0; i < total; i++) {
            // Each pass visits a different row in every 16-row strip.
            int x = 2 * (i % 1024) + (seed & 1);
            int y = 16 * ((i % N) / 1024) + 2 * (i / N);
            if (seam) {
                int p = ((i / 8) & 1) * 1024 + (i % 4) + ((i & 4) ? 1020 : 0);
                if (i & 16)
                    y = p;
                else
                    x = p;
            }
            int dx = int(rng() % 31) - 15, dy = int(rng() % 31) - 15;
            int bias = max(abs(dx), abs(dy));
            bool hard = name == "contact" || ((x / 32 + y / 32) & 7) == 0;
            int slack = hard ? int(rng() % 89) - 44 : (rng() & 1) ? 400 : -400;
            int raw = (rough ? 32768 : get(x,y)) + bias + slack;
            if (seam) {
                switch ((i / 32) % 5) {
                case 0: raw = 0; break;
                case 1: raw = 65536 + bias + 1; break;
                case 2: raw = get(x,y) + bias; break;
                default: raw = 32768 + bias;
                }
            }
            inputs[i] = {coord(x, dx), coord(y, dy), U(max(0, raw)), rng() & 255u};
        }
        if (name == "shuffle")
            for (U i = 0; i < total; i += N)
                shuffle(inputs.begin() + i, inputs.begin() + i + N, rng);
        if (checking)
            bounds();
    }

    void bounds() {
        tile.resize(Atlas::tiles);
        wide.resize(Atlas::tiles);
        for (int y = 0; y < W; y++)
            for (int x = 0; x < W; x++)
                tile[(y >> 3) * 256 + (x >> 3)].add(get(x,y));
        // Enumerate the expanded rectangle directly instead of merging records.
        for (int y = 0; y < W; y += 8)
            for (int x = 0; x < W; x += 8) {
                Range &r = wide[(y >> 3) * 256 + (x >> 3)];
                for (int j = y; j < min(y + 16, (y | 1023) + 1); j++)
                    for (int i = x; i < min(x + 16, (x | 1023) + 1); i++)
                        r.add(get(i,j));
            }
    }

    void upload(Atlas &a) const {
        vector<float> values(depth.size());
        transform(depth.begin(), depth.end(), values.begin(), [](int z){return z / 65536.f;});
        a.stage(values, inputs.data());
    }

    // Independent reference. Enumerate four weighted comparisons at every
    // bilinear position. The largest numerator is 49 * 256.
    int filter(Query q, int k, bool atlas) const {
        int x = q.cx(), y = q.cy(), z = q.z(), r = (k - 1) / 2;
        int x0 = atlas ? (x & ~1023) : 0, y0 = atlas ? (y & ~1023) : 0;
        int x1 = atlas ? (x | 1023) : W - 1, y1 = atlas ? (y | 1023) : W - 1;
        int a = q.phase & 15, b = q.phase >> 4, sum = 0;
        for (int j = y - r; j <= y + r; j++) {
            int top = clamp(j, y0, y1), bottom = clamp(j + 1, y0, y1);
            for (int i = x - r; i <= x + r; i++) {
                int left = clamp(i, x0, x1), right = clamp(i + 1, x0, x1);
                int first = (16 - a) * (get(left, top) >= z) + a * (get(right, top) >= z);
                int last = (16 - a) * (get(left, bottom) >= z) + a * (get(right, bottom) >= z);
                sum += (16 - b) * first + b * last;
            }
        }
        return sum;
    }

    Census oracle(int k) const {
        Census c;
        c.target.resize(total);
        for (auto &v : c.route)
            v.resize(total);
        const int maxValue = k * k * 256;
        for (U i = 0; i < total; i++) {
            Query q = inputs[i];
            int x = q.cx(), y = q.cy(), z = q.z(), r = (k - 1) / 2;
            int l = max(x - r, x & ~1023), u = min(x - r + k, x | 1023);
            int t = max(y - r, y & ~1023), b = min(y - r + k, y | 1023);
            int value = filter(q, k, true);
            c.target[i] = value;
            c.partial += value > 0 && value < maxValue;
            c.ties += z == get(x,y);
            c.nearZ += z == 0;
            c.farZ += z == 65536;
            if (l > x - r || u < x - r + k || t > y - r || b < y - r + k) {
                c.cross++;
                c.bleed += filter(q, k, false) != value;
            }
            int naive = tile[(y >> 3) * 256 + (x >> 3)].proof(z);
            c.invalid += naive != 2 && value != maxValue * naive;
            Range box;
            for (int j = t >> 3; j <= (b >> 3); j++)
                for (int h = l >> 3; h <= (u >> 3); h++) {
                    auto p = tile[j * 256 + h];
                    box.add(p.low);
                    box.add(p.high);
                }
            const auto &expanded = wide[(t >> 3) * 256 + (l >> 3)];
            test(box.low >= expanded.low && box.high <= expanded.high, "Bad superset");
            for (int h = 0; h < 2; h++) {
                int decision = (h ? expanded : box).proof(z);
                test(decision == 2 || value == decision * maxValue, "Invalid CPU certificate");
                c.solved[h] += decision != 2;
                c.route[h][i] = (unsigned char)decision;
            }
        }
        for (int h = 0; h < 2; h++)
            for (U i = 0; i < total; i += 32) {
                auto p = c.route[h].data() + i;
                c.busy[h] += find(p,p+32,2) != p+32;
            }
        return c;
    }
};
