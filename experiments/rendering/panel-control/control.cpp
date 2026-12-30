// Diffuse area lighting. Cross-fit a control, or integrate a certified part
// of the visible set and concentrate samples on the remaining interval.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
struct Rect {
    double l, b, r, t;
};
struct Scene {
    const char *name;
    vector<Rect> boxes;
};
struct Point {
    double x, y, z;
};
constexpr int points = 32, trials = 2048, blocks = 20;
constexpr double proxy = 0.08;
const vector<Scene> scenes = {
    {"edge", {{.123, -1, 1, 1}}},
    {"steps",
     {{.32, -1, 1, 1}, {-.22, -1, .32, -.5}, {-.06, -.5, .32, 0}, {.12, 0, .32, .5}, {.23, .5, .32, 1}}},
    {"notch", {{.31, -1, 1, 1}, {-.14, -1, 1, -.12}, {-.19, .15, 1, 1}}},
    {"grille",
     {{-.79, -1, -.71, 1},
      {-.49, -1, -.41, 1},
      {-.19, -1, -.11, 1},
      {.11, -1, .19, 1},
      {.41, -1, .49, 1},
      {.71, -1, .79, 1}}},
    {"reverse", {{-1, -1, .08, 1}}},
    {"clear", {}},
    {"dark", {{-1, -1, 1, 1}}}};
double primitive(double x, double y, double z) {
    double a = sqrt(z * z + x * x), b = sqrt(z * z + y * y);
    return .5 * (x / a * atan(y / a) + y / b * atan(x / b));
}
double exact(Point p, Rect q) {
    if (q.r <= q.l || q.t <= q.b)
        return 0;
    auto f = [p](double x, double y) { return primitive(x - p.x, y - p.y, p.z); };
    return f(q.r, q.t) - f(q.l, q.t) - f(q.r, q.b) + f(q.l, q.b);
}
double g(Point p, double x, double y) {
    double a = x - p.x, b = y - p.y, d = a * a + b * b + p.z * p.z;
    return p.z * p.z / (d * d);
}
bool visible(const Scene &s, double x, double y) {
    for (auto q : s.boxes)
        if (x >= q.l && x < q.r && y >= q.b && y < q.t)
            return false;
    return true;
}
struct Band {
    double l = 1, r = 1;
};
Band bound(const Scene &s, double b, double t) {
    Band h;
    for (auto q : s.boxes) {
        if (q.b < t && q.t > b)
            h.l = min(h.l, q.l);
        if (q.r == 1 && q.b <= b && q.t >= t)
            h.r = min(h.r, q.l);
    }
    return h;
}
// Split at every boundary. Visibility is constant in each resulting cell.
double reference(const Scene &s, Point p) {
    vector<double> xs = {-1, 1}, ys = {-1, -.5, 0, .5, 1};
    for (auto q : s.boxes) {
        xs.push_back(q.l);
        xs.push_back(q.r);
        ys.push_back(q.b);
        ys.push_back(q.t);
    }
    auto order = [](auto &a) {
        sort(a.begin(), a.end());
        a.erase(unique(a.begin(), a.end()), a.end());
    };
    order(xs);
    order(ys);
    double v = 0;
    for (size_t i = 1; i < xs.size(); ++i)
        for (size_t j = 1; j < ys.size(); ++j) {
            double x = .5 * (xs[i - 1] + xs[i]), y = .5 * (ys[j - 1] + ys[j]);
            bool lit = visible(s, x, y);
            for (int n : {1, 4}) {
                double b = -1 + floor((y + 1) * n / 2) * (2. / n);
                auto h = bound(s, b, b + 2. / n);
                if (h.l > h.r || (x < h.l && !lit) || (x >= h.r && lit))
                    throw runtime_error("bad bound");
            }
            if (lit)
                v += exact(p, {xs[i - 1], ys[j - 1], xs[i], ys[j]});
        }
    return v;
}
// Integrate a union of rectangle shadows by sweeping horizontal slabs.
// This alternative can use every boundary in the supplied projected geometry.
double sweep(const Scene &s, Point p) {
    constexpr size_t capacity = 12;
    if (s.boxes.size() > capacity)
        throw runtime_error("too many blockers");
    array<double, 2 + 2 * capacity> y{-1, 1};
    int n = 2;
    for (auto q : s.boxes) {
        y[n++] = q.b;
        y[n++] = q.t;
    }
    sort(y.begin(), y.begin() + n);
    double sum = 0;
    for (int j = 1; j < n; j++) {
        double b = y[j - 1], t = y[j];
        if (t == b)
            continue;
        array<pair<double, double>, capacity> spans;
        int count = 0;
        for (auto q : s.boxes)
            if (q.b <= b && q.t >= t)
                spans[count++] = {q.l, q.r};
        sort(spans.begin(), spans.begin() + count);
        double x = -1;
        for (int k = 0; k < count; k++) {
            auto [l, r] = spans[k];
            if (l > x)
                sum += exact(p, {x, b, l, t});
            x = max(x, r);
        }
        if (x < 1)
            sum += exact(p, {x, b, 1, t});
    }
    return sum;
}
// Independent composite 8-point Gauss rule for the rectangular primitive.
void quadrature(Point p, Rect q) {
    const double nodes[] = {.1834346424956498, .525532409916329, .7966664774136267, .9602898564975363};
    const double weights[] = {.362683783378362, .3137066458778873, .2223810344533745, .1012285362903763};
    double dx = (q.r - q.l) / 16, dy = (q.t - q.b) / 16, value = 0;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    for (int sx : {-1, 1})
                        for (int sy : {-1, 1})
                            value += weights[a] * weights[b] *
                                     g(p, q.l + (2 * i + 1 + sx * nodes[a]) * dx,
                                       q.b + (2 * j + 1 + sy * nodes[b]) * dy);
    if (abs(exact(p, q) - value * dx * dy) > 1e-11)
        throw runtime_error("quadrature mismatch");
}
struct Random {
    mt19937 r;
    double operator()() {
        return (double(r()) + .5) / 4294967296.;
    }
};
enum Policy { IID, GRID, PAIRS, CLEAR, GATE, FOLD, BAND, STRIPS, SMALL, SWEEP, COUNT };
const char *labels[] = {"iid",   "grid", "pairs",  "clearCV", "proxyCV",
                        "fitCV", "band", "strips", "strips4", "sweep"};
struct Sample {
    double value;
    int rays;
};
template <int strips, int count> Sample certified(const Scene &s, Point p, Random &rand) {
    double v = 0;
    int rays = 0;
    constexpr int nx = count == 1 ? 1 : 4, ny = count / nx;
    for (int i = 0; i < strips; i++) {
        double b = -1 + 2. * i / strips, t = b + 2. / strips;
        auto h = bound(s, b, t);
        v += exact(p, {-1, b, h.l, t});
        if (h.r <= h.l)
            continue;
        rays += count;
        double acc = 0;
        for (int j = 0; j < count; j++) {
            double x = h.l + (h.r - h.l) * ((j % nx) + rand()) / nx;
            double y = b + (t - b) * ((j / nx) + rand()) / ny;
            if (visible(s, x, y))
                acc += g(p, x, y);
        }
        v += acc * (t - b) * (h.r - h.l) / count;
    }
    return {v, rays};
}
template <Policy m> Sample solve(const Scene &s, Point p, Random &rand) {
    if constexpr (m == SWEEP)
        return {sweep(s, p), 0};
    if constexpr (m == BAND)
        return certified<1, 16>(s, p, rand);
    if constexpr (m == STRIPS)
        return certified<4, 4>(s, p, rand);
    if constexpr (m == SMALL)
        return certified<4, 1>(s, p, rand);
    double a[2]{}, b[2]{};
    int hits[2]{};
    for (int j = 0; j < 16; j++) {
        double u = rand(), v = rand();
        double x = m == IID ? 2 * u - 1 : -1 + .5 * ((j % 4) + u);
        double y = m == IID                    ? 2 * v - 1
                   : (m == PAIRS || m == FOLD) ? -1 + ((j / 4) % 2 + v)
                                               : -1 + .5 * ((j / 4) + v);
        bool lit = visible(s, x, y);
        if constexpr (m == FOLD) {
            double w = g(p, x, y);
            hits[j / 8] += lit;
            b[j / 8] += w;
            if (lit)
                a[j / 8] += w;
        } else {
            int diff = int(lit) - (m == CLEAR ? 1 : m == GATE ? int(x < proxy) : 0);
            if (diff)
                a[0] += diff * g(p, x, y);
        }
    }
    double value = a[0] * .25;
    if constexpr (m == CLEAR)
        value += exact(p, {-1, -1, 1, 1});
    if constexpr (m == GATE)
        value += exact(p, {-1, -1, proxy, 1});
    if constexpr (m == FOLD) {
        double area = exact(p, {-1, -1, 1, 1});
        value = .25 * (a[0] + a[1]) +
                .5 * ((hits[0] / 8.) * (area - .5 * b[1]) + (hits[1] / 8.) * (area - .5 * b[0]));
    }
    return {value, 16};
}
struct Report {
    double sum = 0, squares = 0, peak = 0, us = 0;
    int rays = 0;
};
struct Target {
    Point p;
    double truth, full;
};
template <Policy m>
__declspec(noinline) Report evaluate(const Scene &s, const array<Target, points> &set,
                                     unsigned int seed) {
    using Clock = chrono::steady_clock;
    Random random{mt19937(seed)};
    array<Sample, trials> out;
    auto start = Clock::now();
    for (int i = 0; i < trials; ++i)
        out[i] = solve<m>(s, set[i % points].p, random);
    Report r;
    r.us = chrono::duration<double, micro>(Clock::now() - start).count();
    for (int i = 0; i < trials; ++i) {
        const auto &p = set[i % points];
        double err = (out[i].value - p.truth) / p.full;
        if (!isfinite(err))
            throw runtime_error("nonfinite answer");
        r.sum += err;
        r.squares += err * err;
        r.peak = max(r.peak, abs(err));
        r.rays += out[i].rays;
    }
    return r;
}
int main(int argc, char **argv) try {
    bool audit = argc == 2 && string(argv[1]) == "--audit";
    if (argc != 1 && !audit)
        throw runtime_error("Expected no options or --audit");
    using F = Report (*)(const Scene &, const array<Target, points> &, unsigned int);
    F methods[] = {evaluate<IID>,  evaluate<GRID>, evaluate<PAIRS>,  evaluate<CLEAR>, evaluate<GATE>,
                   evaluate<FOLD>, evaluate<BAND>, evaluate<STRIPS>, evaluate<SMALL>, evaluate<SWEEP>};
    cout << setprecision(13) << "scene,block,method,rays,mean,mse,max_abs,total_us\n";
    mt19937 order(55211);
    for (const Scene &scene : scenes) {
        array<Target, points> set;
        for (int j = 0; j < points; ++j) {
            Point p = {-.35 + .1 * (j % 8), -.3 + .2 * (j / 8), .55};
            set[j] = {p, reference(scene, p), exact(p, {-1, -1, 1, 1})};
            quadrature(p, {-1, -1, 1, 1});
            quadrature(p, {-1, -.5, proxy, 1});
            if (abs(set[j].truth - sweep(scene, p)) > 1e-12)
                throw runtime_error("sweep mismatch");
        }
        if (audit) {
            int which = string(scene.name) == "edge"     ? GATE
                        : string(scene.name) == "notch"  ? CLEAR
                        : string(scene.name) == "grille" ? SMALL
                                                         : -1;
            if (which < 0)
                continue;
            for (int k = 0; k < 512; ++k) {
                auto r = methods[which](scene, set, 70001 + k);
                cout << scene.name << "," << k << "," << labels[which] << "," << r.rays / trials << ","
                     << r.sum / trials << "," << r.squares / trials << "," << r.peak << "," << r.us
                     << "\n";
            }
            continue;
        }
        array<int, COUNT> ids;
        iota(ids.begin(), ids.end(), 0);
        for (int block = -2; block < blocks; block++) {
            shuffle(ids.begin(), ids.end(), order);
            for (int m : ids) {
                auto r = methods[m](scene, set, 8731 + block);
                if (block >= 0)
                    cout << scene.name << "," << block << "," << labels[m] << "," << r.rays / trials
                         << "," << r.sum / trials << "," << r.squares / trials << "," << r.peak << ","
                         << r.us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
