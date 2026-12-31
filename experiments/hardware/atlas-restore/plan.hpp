#pragma once
#include "../shadow-reuse/device.hpp"
#include <cmath>
#include <numeric>
constexpr U Z = 4096, frames = 8, maxParts = 12;
struct Ball {
    float x, y, z, r;
};
struct Shape {
    array<Ball, maxParts> parts{};
    U count = 0;
    bool unknown = false;
};
struct Box {
    int x, y, a, b;
}; // half-open bounds
int sizeOf(Box r) { return max(0, r.a - r.x) * max(0, r.b - r.y); }
Box cover(Box p, Box q) {
    if (!sizeOf(p))
        return q;
    if (!sizeOf(q))
        return p;
    return {min(p.x, q.x), min(p.y, q.y), max(p.a, q.a), max(p.b, q.b)};
}
Box project(Ball p, int n) {
    const double z = p.z, r = p.r, q = (z - r) * (z + r);
    if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(z) || !isfinite(r) || r <= 0 || z - r <= 1)
        return {0, 0, n, n};
    auto span = [&](double t) {
        double center = t * z, half = r * sqrt(t * t + q);
        auto pixel = [&](double s) { return clamp((1 + s / q) * (.5 * n), 0., double(n)); };
        return pair<int, int>{max(0, int(floor(pixel(center - half))) - 2),
                              min(n, int(ceil(pixel(center + half))) + 2)};
    };
    auto x = span(p.x), y = span(p.y);
    return {x.first, y.first, x.second, y.second};
}
enum Method { Full, Both, Previous, Split, Aligned, Current, SkipReset, Cost };
const vector<string> methods = {"full",    "both",    "previous", "split",
                                "aligned", "current", "noreset",  "cost"};
struct Fixture {
    string label;
    U side, faces, parts;
    float radius;
};
const vector<Fixture> tests79 = {
#ifdef HOLDOUT
    {"h64", 64, 88, 4, .09f},
    {"h128", 128, 68, 3, .10f},
    {"h256", 256, 36, 3, .10f},
    {"h512", 512, 12, 3, .10f},
    {"h1024", 1024, 4, 3, .10f},
    {"packed", 1024, 4, 8, .24f},
    {"sparse", 1024, 4, 8, .06f},
    {"scatter", 512, 16, 7, .075f},
    {"offaxis", 512, 16, 3, .29f},
    {"handoff", 512, 16, 4, .14f},
    {"clipped", 256, 48, 5, .095f},
    {"crowded", 256, 48, 10, .18f}
#else
    {"small", 1024, 4, 1, .07f},   {"walk", 1024, 4, 1, .21f},   {"rush", 1024, 4, 1, .4f},
    {"wide", 1024, 4, 1, .85f},    {"pair", 1024, 4, 2, .12f},   {"crowd", 1024, 4, 9, .115f},
    {"overlap", 512, 12, 5, .19f}, {"depart", 512, 12, 1, .22f}, {"edge", 512, 12, 2, .24f},
    {"near", 512, 12, 1, .78f},    {"unknown", 512, 12, 2, .1f}, {"reassign", 512, 12, 1, .13f},
    {"many", 256, 48, 2, .17f},    {"tiny", 64, 96, 3, .07f}
#endif
};
struct Frame {
    vector<Shape> casters;
    vector<U> keys;
};
struct Route {
    Fixture f;
    array<Frame, frames + 1> state;
    Route(Fixture f, U seed) : f(f) {
        for (U t = 0; t <= frames; t++) {
            for (U j = 0; j < f.faces; j++) {
                Shape s{};
                s.count = f.parts;
                if (f.label == "depart" && (t + j) % 5 < 2)
                    s.count = 0;
                s.unknown = f.label == "unknown" && t % 3 == 0;
                U key = (f.label == "reassign" && t >= 3 && t < 7 && j % 2 == 0) ? j + f.faces : j;

#ifdef HOLDOUT
                s.count = 1 + (t + j + seed) % f.parts;
                if ((3 * t + j + seed) % 11 < 2)
                    s.count = 0;
                if (f.label == "handoff" && (t == 2 || t == 3 || t == 7) && j % 3 == 0)
                    key = j + f.faces;
                if (f.label == "clipped" && (t + j) % 9 == 0)
                    s.unknown = true;
#endif
                state[t].keys.push_back(key);
                for (U i = 0; i < s.count; i++) {
                    float phase = .68f * t + .71f * j + 2.3f * i + .27f * seed;
                    float x = .53f * sinf(phase), y = .41f * cosf(phase * .69f);
                    float z = 3.5f + .4f * sinf(phase * .5f);
                    if (f.label == "rush")
                        x = (t % 2 ? .83f : -.83f);
                    if (f.label == "overlap") {
                        x *= .28f;
                        y *= .22f;
                    }
                    if (f.label == "edge") {
                        x = .99f + .26f * sinf(phase);
                        y = 1.09f * cosf(phase);
                    }
                    if (f.label == "near")
                        z = 1.8f;
                    if (f.label == "pair" || f.label == "crowd") {
                        x = x * .18f + .70f * (int(i % 3) - 1);
                        y = y * .26f + .66f * (int(i / 3) - 1);
                        if (f.parts == 2) {
                            x = (i ? .68f : -.68f) + .09f * sinf(phase);
                            y = x * .91f;
                        }
                    }
#ifdef HOLDOUT
                    x = .80f * cosf(phase + .3f * i);
                    y = .74f * sinf(phase * 1.34f - .7f * i);
                    if (f.label == "offaxis") {
                        x += .62f;
                        y += .53f;
                    }
                    if (f.label == "clipped" && (i + t + j) % 6 == 0)
                        z = 1.05f;
                    if (f.label == "packed") {
                        x *= .36f;
                        y *= .36f;
                    }
#endif
                    s.parts[i] = {x * z, y * z, z, f.radius * z};
                }
                state[t].casters.push_back(s);
            }
        }
    }
};
struct Boxes {
    array<Box, maxParts> bounds;
    int n = 0;
    void add(Box b) {
        if (!sizeOf(b))
            return;
        // Merge until rectangles are pairwise disjoint. Revisit earlier
        // entries if the bounding box grew after a merge.
        for (int i = 0; i < n;) {
            Box a = bounds[i];
            if (a.a <= b.x || a.x >= b.a || a.b <= b.y || a.y >= b.b) {
                i++;
                continue;
            }
            b = cover(a, b);
            bounds[i] = bounds[--n];
            i = 0;
        }
        bounds[n++] = b;
    }
};
struct Batch {
    vector<VkImageCopy> copies;
    uint64_t pixels = 0;
    void prepare(const Route &route, U t, U method) {
        copies.clear();
        pixels = 0;
        const auto &f = route.f;
        int n = int(f.side), columns = Z / n;
        const Frame &now = route.state[t], &old = route.state[t ? t - 1 : 0];
        auto offset = [&](int id, Box b) {
            return VkOffset3D{n * (id % columns) + b.x, n * (id / columns) + b.y, 0};
        };
        for (U j = 0; j < f.faces; ++j) {
            auto emit = [&](Box b) {
                if (!sizeOf(b))
                    return;
                VkImageSubresourceLayers sub{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                copies.push_back(
                    {sub, offset(now.keys[j], b), sub, offset(j, b), {U(b.a - b.x), U(b.b - b.y), 1}});
                pixels += sizeOf(b);
            };
            const Shape &a = old.casters[j], &b = now.casters[j];
            if (!t || (method != SkipReset && old.keys[j] != now.keys[j])) {
                emit({0, 0, n, n});
                continue;
            }
            if (!a.count && !b.count)
                continue;
            if (method == Full || a.unknown || (b.unknown && method == Both)) {
                emit({0, 0, n, n});
                continue;
            }
            Boxes list;
#ifdef HOLDOUT
            constexpr int extra = 24576;
            bool choose = method == Cost && n * n > extra && a.count > 1;
#endif
            Box hull{};
            auto collect = [&](const Shape &s) {
                for (U i = 0; i < s.count; ++i) {
                    auto rect = project(s.parts[i], n);
                    if (method == Aligned) {
                        rect = {rect.x & ~15, rect.y & ~15, (rect.a + 15) & ~15, (rect.b + 15) & ~15};
                    }
#ifdef HOLDOUT
                    if (choose) {
                        list.add(rect);
                        hull = cover(hull, rect);
                    } else
#endif
                        if (method == Split || method == Aligned)
                        list.add(rect);
                    else
                        hull = cover(hull, rect);
                }
            };
            if (method != Current)
                collect(a);
            if (method == Both || method == Current)
                collect(b);
#ifdef HOLDOUT
            if (choose) {
                int cost = (list.n - 1) * extra;
                for (int i = 0; i < list.n; i++)
                    cost += sizeOf(list.bounds[i]);
                if (cost < sizeOf(hull))
                    hull = {};
                else
                    list.n = 0;
            }
#endif
            emit(hull);
            for (int i = 0; i < list.n; i++)
                emit(list.bounds[i]);
        }
    }
};
