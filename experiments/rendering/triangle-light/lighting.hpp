#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

constexpr double Z = .55;
constexpr int limit = 7, views = 24;
struct V {
    double x, y;
    V operator+(V b) const { return {x + b.x, y + b.y}; }
    V operator-(V b) const { return {x - b.x, y - b.y}; }
    V operator*(double t) const { return {x * t, y * t}; }
};
double det(V a, V b) { return a.x * b.y - a.y * b.x; }
double dot(V a, V b) { return a.x * b.x + a.y * b.y; }
double side(V a, V b, V p) { return det(b - a, p - a); }
struct Vertex {
    V xy;
    double z;
};
using Face = array<Vertex, 3>;
using Tri = array<V, 3>;
struct Scene {
    V receiver;
    Face mesh[limit];
    int n = 0;
    bool textured = false;
};
struct Projection {
    Tri tri[limit];
    int n;
};
const vector<string> scenes = {"blade",  "reverse", "overlap", "mesh", "scattered",
                               "sliver", "crowd",   "texture", "dark"};

Scene generate(string name, int j) {
    double phase = 6.283185307179586 * (j % 8) / 8;
    Scene s{};
    s.textured = name == "texture";
    s.receiver = {.18 * (j / 8 - 1) + .025 * cos(phase), .11 * sin(phase + .4)};
    auto vertex = [](double x, double y, double f) { return Vertex{{x * f, y * f}, Z * f}; };
    auto add = [&](V a, V b, V c, double f) {
        if (s.n >= limit)
            throw runtime_error("too many faces");
        s.mesh[s.n++] = {vertex(a.x, a.y, f), vertex(b.x, b.y, f + .05), vertex(c.x, c.y, f - .04)};
    };
    double x = .20 * sin(phase), y = .08 * cos(phase);
    if (name == "blade" || name == "reverse") {
        double dir = name == "blade" ? 1 : -1;
        add({dir * (x - .15), -1.45}, {1.65 * dir, .05}, {dir * (x + .16), 1.6}, .56);
    } else if (name == "mesh") {
        auto a = vertex(x - .53, y - .66, .51), b = vertex(x + .47, y - .72, .59);
        auto c = vertex(x + .59, y + .76, .55), d = vertex(x - .44, y + .62, .47);
        s.mesh[0] = {a, b, c};
        s.mesh[1] = {d, c, a};
        s.n = 2;
    } else if (name == "dark") {
        add({-4, -3}, {4, -3}, {0, 5}, .63);
    } else if (name == "sliver") {
        add({x - .91, -.66}, {x + .11 + y, .07}, {x - .44, .78}, .52);
        add({x - .09, .16}, {x + .68, -.75}, {x + .92, .79}, .52);
    } else if (name == "scattered") {
        for (int i = 0; i < 4; i++) {
            double a = (i % 2 ? .5 : -.5) + x, b = (i / 2 ? .5 : -.5) + y;
            add({a - .24, b - .26}, {a + .27, b - .2}, {a + .07, b + .23}, .55 + .04 * i);
        }
    } else {
        add({x - .91, -.69}, {x + .38, -.26}, {x - .03, .9}, .53);
        add({.31, y - .98}, {.98, y + .82}, {-.66, y + .32}, .33);
        add({-.87, .43 + x}, {.9, -.22 + x}, {-.08, .62 + x}, .71);
        if (name == "crowd")
            for (int i = 0; i < 4; i++) {
                double z = .7 * i + phase;
                V a{.54 * cos(z), .58 * sin(z)};
                add(a + V{-.41, -.49}, a + V{.51, -.25}, a + V{.08, .52}, .35 + .08 * i);
            }
    }
    return s;
}

Projection project(const Scene &s) {
    Projection p{};
    p.n = s.n;
    for (int i = 0; i < p.n; i++) {
        auto &tri = p.tri[i];
        for (int k = 0; k < 3; k++) {
            auto v = s.mesh[i][k];
            tri[k] = s.receiver + (v.xy - s.receiver) * (Z / v.z);
        }
        if (side(tri[0], tri[1], tri[2]) < 0)
            swap(tri[1], tri[2]);
    }
    return p;
}

bool covers(const Tri &t, V point) {
    return side(t[0], t[1], point) >= 0 && side(t[1], t[2], point) >= 0 && side(t[2], t[0], point) >= 0;
}
bool clear(const Projection &p, V x) {
    for (int i = 0; i < p.n; i++)
        if (covers(p.tri[i], x))
            return false;
    return true;
}

struct Rect {
    double l, b, r, t, gain;
};
constexpr Rect patches[] = {
    {-1, -1, 1, 1, 1}, {-1, -1, 0, 0, .2}, {0, -1, 1, 0, 1.7}, {-1, 0, 0, 1, 1.15}, {0, 0, 1, 1, .35}};
double radiance(V a, bool textured) {
    return textured ? patches[1 + int(a.x >= 0) + 2 * int(a.y >= 0)].gain : 1;
}
template <class F> double integrateCells(const Scene &s, F integrate) {
    if (!s.textured)
        return integrate(patches[0]);
    double sum = 0;
    for (int i = 1; i <= 4; i++)
        sum += patches[i].gain * integrate(patches[i]);
    return sum;
}

double flux(V a, V b, V receiver) {
    a = a - receiver;
    b = b - receiver;
    double k = det(a, b);
    V d = b - a;
    double h = sqrt(Z * Z * dot(d, d) + k * k);
    if (h == 0)
        return 0;
    return .5 * k / h * atan2(h, Z * Z + dot(a, b));
}

struct Poly {
    V p[4 + 3 * limit + 2];
    int n;
    void push(V v) {
        if (n >= int(size(p)))
            throw runtime_error("vertex capacity");
        p[n++] = v;
    }
    double value(V r) const {
        double v = 0;
        for (int i = 0; i < n; i++)
            v += flux(p[i], p[(i + 1) % n], r);
        return v;
    }
};
Poly rectangle(Rect box) {
    Poly p{};
    p.n = 0;
    p.push({box.l, box.b});
    p.push({box.r, box.b});
    p.push({box.r, box.t});
    p.push({box.l, box.t});
    return p;
}
void split(const Poly &p, V a, V b, Poly &in, Poly &out) {
    in.n = out.n = 0;
    for (int i = 0; i < p.n; i++) {
        V u = p.p[i], v = p.p[(i + 1) % p.n];
        double x = side(a, b, u), y = side(a, b, v);
        if (x >= 0)
            in.push(u);
        if (x <= 0)
            out.push(u);
        if ((x < 0 && y > 0) || (x > 0 && y < 0)) {
            V q = u + (v - u) * (x / (x - y));
            in.push(q);
            out.push(q);
        }
    }
}

// Recursion passes only the visible fragments to the next blocker.
// At each step at most three convex outside pieces are emitted.
double fragments(const Projection &q, int index, const Poly &p, V receiver) {
    if (p.n < 3)
        return 0;
    if (index == q.n)
        return p.value(receiver);
    auto &tri = q.tri[index];
    // Avoid fragmenting a polygon wholly outside a supporting line.
    for (int e = 0; e < 3; e++) {
        int i = 0;
        while (i < p.n && side(tri[e], tri[(e + 1) % 3], p.p[i]) <= 0)
            i++;
        if (i == p.n)
            return fragments(q, index + 1, p, receiver);
    }
    double sum = 0;
    Poly scratch[2], outside;
    const Poly *inside = &p;
    for (int j = 0; j < 3 && inside->n >= 3; j++) {
        split(*inside, tri[j], tri[(j + 1) % 3], scratch[j & 1], outside);
        sum += fragments(q, index + 1, outside, receiver);
        inside = &scratch[j & 1];
    }
    return sum;
}
double clip(const Scene &s, const Projection &p) {
    return integrateCells(s, [&](Rect r) { return fragments(p, 0, rectangle(r), s.receiver); });
}

// Restrict the parameter on a+t*(b-a) to the positive halfspaces of a convex polygon.
// Coincident supporting lines fall back to fragment clipping for ownership.
struct Range {
    double l, h;
};
bool interval(V a, V b, const V *poly, int n, Range &t, bool &ambiguous) {
    for (int j = 0; j < n; j++) {
        V u = poly[j], v = poly[(j + 1) % n];
        double x = side(u, v, a), y = side(u, v, b);
        if (max(abs(x), abs(y)) < 1e-12)
            ambiguous = true;
        if (x < 0 && y < 0)
            return false;
        if (x < 0)
            t.l = max(t.l, x / (x - y));
        else if (y < 0)
            t.h = min(t.h, x / (x - y));
        if (t.l >= t.h)
            return false;
    }
    return true;
}

double perimeter(const Scene &s, const Projection &p, Rect r, bool &fallback) {
    auto box = rectangle(r);
    double sum = 0;
    bool ambiguous = false;
    for (int i = -1; i < p.n; i++) {
        int n = i < 0 ? 4 : 3;
        auto corners = i < 0 ? box.p : p.tri[i].data();
        for (int j = 0; j < n; j++) {
            V a = corners[j], b = corners[(j + 1) % n], d = b - a;
            Range full{0, 1};
            if (i >= 0 && !interval(a, b, box.p, 4, full, ambiguous))
                continue;
            Range blocks[limit];
            int count = 0;
            for (int z = 0; z < p.n; z++)
                if (i != z) {
                    Range t = full;
                    if (interval(a, b, p.tri[z].data(), 3, t, ambiguous))
                        blocks[count++] = t;
                }
            if (ambiguous) {
                fallback = true;
                return fragments(p, 0, box, s.receiver);
            }
            sort(blocks, blocks + count, [](Range x, Range y) { return x.l < y.l; });
            auto emit = [&](double x, double y) {
                if (x < y)
                    sum += (i < 0 ? 1 : -1) * flux(a + d * x, a + d * y, s.receiver);
            };
            double cursor = full.l;
            for (int k = 0; k < count; k++) {
                emit(cursor, blocks[k].l);
                cursor = max(cursor, blocks[k].h);
            }
            emit(cursor, full.h);
        }
    }
    if (ambiguous) {
        fallback = true;
        return fragments(p, 0, box, s.receiver);
    }
    return sum;
}
double contour(const Scene &s, const Projection &p, bool &fallback) {
    return integrateCells(s, [&](Rect r) { return perimeter(s, p, r, fallback); });
}

// A one-triangle control predicts the exact contribution of the largest
// projected triangle. All remaining occlusion is estimated by sampling.
int predictor(const Projection &p) {
    double best = -1;
    int pick = -1;
    for (int i = 0; i < p.n; i++) {
        auto &a = p.tri[i];
        double area = side(a[0], a[1], a[2]);
        if (area > best) {
            pick = i;
            best = area;
        }
    }
    return pick;
}
double whole(const Scene &s) {
    return integrateCells(s, [&](Rect r) { return rectangle(r).value(s.receiver); });
}

struct Random {
    uint32_t x;
    double draw() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return (double(x) + .5) / 4294967296.;
    }
};
// Additive residual can only be nonzero in overlaps. Enclose the union
// of all pairwise intersections of triangle bounds with one rectangle.
Rect support(const Projection &p) {
    Rect boxes[limit], all = {1, 1, -1, -1, 1};
    for (int i = 0; i < p.n; i++) {
        Rect a = {1, 1, -1, -1, 1};
        for (auto v : p.tri[i]) {
            a.l = min(a.l, v.x);
            a.b = min(a.b, v.y);
            a.r = max(a.r, v.x);
            a.t = max(a.t, v.y);
        }
        boxes[i] = a;
        for (int j = 0; j < i; j++) {
            const auto b = boxes[j];
            double l = max({a.l, b.l, -1.}), r = min({a.r, b.r, 1.});
            double bot = max({a.b, b.b, -1.}), top = min({a.t, b.t, 1.});
            if (l < r && bot < top) {
                all.l = min(all.l, l);
                all.b = min(all.b, bot);
                all.r = max(all.r, r);
                all.t = max(all.t, top);
            }
        }
    }
    return all;
}
// Only the intersection is needed in the alternating sum.
void insideOnly(const Poly &src, V a, V b, Poly &dst) {
    dst.n = 0;
    for (int i = 0; i < src.n; i++) {
        V u = src.p[i], v = src.p[(i + 1) % src.n];
        double x = side(a, b, u), y = side(a, b, v);
        if (x >= 0)
            dst.push(u);
        if ((x < 0 && y > 0) || (x > 0 && y < 0))
            dst.push(u + (v - u) * (x / (x - y)));
    }
}
void overlapPoly(const Poly &input, const Tri &t, Poly &output) {
    Poly scratch;
    insideOnly(input, t[0], t[1], output);
    if (output.n < 3)
        return;
    insideOnly(output, t[1], t[2], scratch);
    if (scratch.n < 3) {
        output.n = 0;
        return;
    }
    insideOnly(scratch, t[2], t[0], output);
}

// Sum over intersecting subsets in index order. An empty intersection
// prunes every superset with that prefix. Count terms only in check mode.
template <bool audit = false>
double subsets(V r, const Projection &p, const Poly &region, int first, int *terms = nullptr) {
    if constexpr (audit)
        ++*terms;
    double value = region.value(r);
    for (int i = first; i < p.n; i++) {
        Poly q;
        overlapPoly(region, p.tri[i], q);
        if (q.n >= 3)
            value -= subsets<audit>(r, p, q, i + 1, terms);
    }
    return value;
}
enum Mode { Grid, Unblocked, One, Additive, Local, Clip, Contour, Subsets };
struct Method {
    Mode mode;
    int n;
};
const vector<string> labels = {"grid", "clear", "one", "sum", "local", "clip", "contour", "subsets"};
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__)
__attribute__((noinline))
#endif
double
estimate(const Scene &s, Method m, Random &rng) {
    auto p = project(s);
    if (m.mode == Subsets)
        return integrateCells(s, [&](Rect r) { return subsets(s.receiver, p, rectangle(r), 0); });
    if (m.mode == Clip)
        return clip(s, p);
    if (m.mode == Contour) {
        bool fallback = false;
        return contour(s, p, fallback);
    }
    double baseline = 0;
    int chosen = -1;
    if (m.mode == Unblocked)
        baseline = whole(s);
    if (m.mode == One) {
        chosen = predictor(p);
        Projection q;
        q.n = 1;
        q.tri[0] = p.tri[chosen];
        baseline = clip(s, q);
    }
    Rect area = patches[0];
    if (m.mode == Additive || m.mode == Local) {
        // P=1-sum_i(blocked_i), possibly negative. Its residual is
        // max(0, number of occluders minus one).
        baseline = whole(s);
        for (int i = 0; i < p.n; i++) {
            baseline -= integrateCells(s, [&](Rect r) {
                Poly a;
                overlapPoly(rectangle(r), p.tri[i], a);
                return a.n >= 3 ? a.value(s.receiver) : 0.;
            });
        }
        if (m.mode == Local) {
            area = support(p);
            if (area.l >= area.r || area.b >= area.t)
                return baseline;
        }
    }
    double sum = 0;
    for (int i = 0; i < m.n; i++)
        for (int j = 0; j < m.n; j++) {
            V a{(j + rng.draw()) * ((area.r - area.l) / m.n) + area.l,
                (i + rng.draw()) * ((area.t - area.b) / m.n) + area.b};
            int w = 0;
            if (m.mode == Additive || m.mode == Local) {
                for (int k = 0; k < p.n; k++)
                    w += covers(p.tri[k], a);
                w = max(0, w - 1);
            } else if (m.mode == One) {
                if (!covers(p.tri[chosen], a)) {
                    for (int k = 0; k < p.n; k++)
                        if (chosen != k && covers(p.tri[k], a)) {
                            w = -1;
                            break;
                        }
                }
            } else
                w = int(clear(p, a)) - int(m.mode == Unblocked);
            if (w) {
                auto v = a - s.receiver;
                double den = Z * Z + dot(v, v);
                sum += w * radiance(a, s.textured) * (Z * Z) / (den * den);
            }
        }
    return baseline + (area.r - area.l) * (area.t - area.b) * sum / (m.n * m.n);
}
