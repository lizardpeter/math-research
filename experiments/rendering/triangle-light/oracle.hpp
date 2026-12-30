#pragma once
#include "lighting.hpp"

// Independent segment/triangle intersection in 3D, with both windings accepted.
struct XYZ {
    double x, y, z;
    XYZ operator-(XYZ b) const { return {x - b.x, y - b.y, z - b.z}; }
};
XYZ cross3(XYZ a, XYZ b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double dot3(XYZ a, XYZ b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
bool hit(const Scene &s, int i, V a) {
    auto v = [&](int j) {
        auto p = s.mesh[i][j];
        return XYZ{p.xy.x, p.xy.y, p.z};
    };
    XYZ origin{s.receiver.x, s.receiver.y, 0}, d = {a.x - origin.x, a.y - origin.y, Z};
    auto x = v(1) - v(0), y = v(2) - v(0), z = origin - v(0), p = cross3(d, y), q = cross3(z, x);
    double denom = dot3(x, p);
    if (abs(denom) < 1e-15)
        return false;
    double u = dot3(z, p) / denom, w = dot3(d, q) / denom, t = dot3(y, q) / denom;
    return u >= 0 && w >= 0 && u + w <= 1 && t > 0 && t < 1;
}

// Integrate vertical slices after cutting x at all possible order changes.
// The y primitive and numerical x quadrature use no polygon edge fluxes.
struct Segment {
    V a, b;
};
double primitive(double x, double y) {
    double c = x * x + Z * Z;
    return Z * Z / (2 * c) * (y / (c + y * y) + atan(y / sqrt(c)) / sqrt(c));
}
double slice(V point, const Projection &p, Rect r, double x) {
    vector<pair<double, double>> spans;
    for (int i = 0; i < p.n; i++) {
        double low = r.t, high = r.b;
        for (int j = 0; j < 3; j++) {
            auto a = p.tri[i][j], b = p.tri[i][(j + 1) % 3];
            if (a.x > b.x)
                swap(a, b);
            if (x < a.x || x >= b.x)
                continue;
            double y = a.y + (x - a.x) * (b.y - a.y) / (b.x - a.x);
            low = min(low, y);
            high = max(high, y);
        }
        low = max(r.b, low);
        high = min(r.t, high);
        if (low < high)
            spans.push_back({low, high});
    }
    auto value = [&](double y) { return primitive(x - point.x, y - point.y); };
    sort(spans.begin(), spans.end());
    double start = r.b, sum = 0;
    for (auto [a, b] : spans) {
        if (a > start)
            sum += value(a) - value(start);
        start = max(start, b);
    }
    if (start < r.t)
        sum += value(r.t) - value(start);
    return sum;
}
double oracle(V receiver, const Projection &p, Rect r) {
    vector<Segment> lines = {{{r.l, r.b}, {r.r, r.b}}, {{r.l, r.t}, {r.r, r.t}}};
    vector<double> events = {r.l, r.r};
    for (int i = 0; i < p.n; i++)
        for (int j = 0; j < 3; j++) {
            auto a = p.tri[i][j], b = p.tri[i][(j + 1) % 3];
            if (a.x > r.l && a.x < r.r)
                events.push_back(a.x);
            for (auto f : lines) {
                auto v = b - a, w = f.b - f.a;
                double h = det(v, w);
                if (abs(h) < 1e-14)
                    continue;
                double u = det(f.a - a, w) / h, t = det(f.a - a, v) / h;
                double x = a.x + u * v.x;
                if (u >= 0 && u <= 1 && t >= 0 && t <= 1 && x > r.l && x < r.r)
                    events.push_back(x);
            }
            lines.push_back({a, b});
        }
    sort(events.begin(), events.end());
    // Positive nodes and weights of 16-point Gauss-Legendre quadrature.
    const double node[] = {.09501250983763744, .28160355077925891, .45801677765722739,
                           .61787624440264375, .75540440835500303, .86563120238783174,
                           .94457502307323258, .98940093499164993};
    const double weight[] = {.18945061045506850, .18260341504492359, .16915651939500254,
                             .14959598881657673, .12462897125553387, .09515851168249278,
                             .06225352393864789, .02715245941175409};
    double sum = 0;
    for (size_t i = 1; i < events.size(); i++) {
        auto a = events[i - 1], b = events[i];
        if (b - a < 1e-14)
            continue;
        // Subdivide steep edges in x and y for rapidly varying slice endpoints.
        double scale = 1;
        for (auto z : lines) {
            if (min(z.a.x, z.b.x) > a + 1e-13 || max(z.a.x, z.b.x) < b - 1e-13 ||
                abs(z.a.x - z.b.x) < 1e-13)
                continue;
            scale = max(scale, abs((z.a.y - z.b.y) / (z.a.x - z.b.x)));
        }
        int pieces = max(1, int(ceil(min(4., (b - a) * scale) * 5)));
        double radius = (b - a) / (2 * pieces);
        for (int j = 0; j < pieces; j++) {
            double center = a + (2 * j + 1) * radius;
            for (int k = 0; k < 8; k++)
                for (int sign : {-1, 1})
                    sum += radius * weight[k] * slice(receiver, p, r, center + sign * radius * node[k]);
        }
    }
    return sum;
}

struct Reference {
    double truth, full, clipError, contourError;
    bool fallback;
};
Reference verify(const Scene &s, mt19937 &rng) {
    auto p = project(s);
    for (int i = 0; i < p.n; i++) {
        auto &t = p.tri[i];
        if (side(t[0], t[1], t[2]) <= 1e-10)
            throw runtime_error("degenerate projection");
        for (int k = 0; k < 512; k++) {
            V a{(double(rng()) + .5) / 2147483648. - 1, (double(rng()) + .5) / 2147483648. - 1};
            if (hit(s, i, a) != covers(t, a))
                throw runtime_error("3D projection check");
        }
    }
    bool fallback = false;
    double truth = integrateCells(s, [&](Rect r) { return oracle(s.receiver, p, r); });
    double lamp = integrateCells(s, [&](Rect r) { return oracle(s.receiver, Projection{}, r); });
    double e1 = abs(clip(s, p) - truth), e2 = abs(contour(s, p, fallback) - truth);
    if (!isfinite(truth + e1 + e2 + lamp) || lamp <= 0 || truth < -1e-12 || truth > lamp + 1e-10 ||
        e1 > 1e-9 || e2 > 1e-9 || abs(whole(s) - lamp) > 1e-10) {
        cerr << truth << " " << lamp << " " << e1 << " " << e2 << "\n";
        throw runtime_error("analytic comparison");
    }
    return {truth, lamp, e1, e2, fallback};
}
