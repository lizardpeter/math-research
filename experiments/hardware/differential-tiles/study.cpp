#include "../shadow-reuse/device.hpp"
#include <cmath>
constexpr U K = 4 * N, inputWords = 4 * (2 * N + 32);
static_assert(N == 512 * 256);
const vector<string> methods = {"direct", "regular", "single", "pair",   "gate", "hold",   "blind",
                                "grid",   "split",   "table",  "moment", "twin", "literal"};
const vector<string> labels = {"flat", "wave", "steps",  "spikes", "noise", "moving",
                               "four", "near", "broken", "patch",  "offset"};
const char *checkColumns = "case,method,count,taps,reused,mismatch,diffuse_peak,over,highlight_"
                           "peak,highlight_delta,reference_change";
struct Pt {
    float x, y, z, w;
};
struct D3 {
    double x, y, z;
    D3 operator+(D3 v) const { return {x + v.x, y + v.y, z + v.z}; }
    D3 operator-(D3 v) const { return {x - v.x, y - v.y, z - v.z}; }
    D3 operator*(double a) const { return {x * a, y * a, z * a}; }
};
D3 xyz(Pt p) { return {p.x, p.y, p.z}; }
double inner(D3 a, D3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
D3 unit(D3 a) { return a * (1 / sqrt(inner(a, a))); }
Pt pack(D3 a, float w = 0) { return {float(a.x), float(a.y), float(a.z), w}; }

vector<Pt> generate(int sc) {
    vector<Pt> buf(2 * N + 32);
    mt19937 engine(55329 + (sc == 6 ? 1 : sc));
    auto u = [&]() { return (engine() >> 8) / 16777216.; };
    auto rnd = [&]() { return 2 * u() - 1; };
    int side = sc == 6 ? 2 : 4;
    for (int j = 0; j < 8; j++) {
        double angle = j * acos(-1.) * .25 + (sc == 5 ? .42 : 0.);
        buf[2 * N + j] =
            pack({1.2 * cos(angle) + (sc == 10 ? .45 : 0), 1.2 * sin(angle), sc == 7 ? 1.4 : 4.},
                 float(side * side));
        buf[2 * N + 8 + j] = pack({.6 + .4 * cos(angle), .6 + .4 * sin(angle), .2 + .1 * j});
    }
    for (int k = 0; k < side * side; k++)
        buf[2 * N + 16 + k] = pack({.25 * ((2 * (k % side) + 1.) / side - 1),
                                    .25 * ((2 * (k / side) + 1.) / side - 1), 0});
    for (U i = 0; i < N; ++i) {
        int x = i % 512, y = i / 512;
        double px = (x - 255.5) / 256., py = (y - 127.5) / 256.;
        double wave = .07 * sin(px * 7) * cos(py * 6), z = wave;
        if (sc == 0 || sc == 7)
            z = 0.;
        if (sc == 2)
            z += (x % 4 < 2 ? .17 : -.17);
        if (sc == 3 && (x % 8 == 2 && y % 8 == 1))
            z += .29;
        if (sc == 4)
            z = .21 * rnd();
        if (sc == 8)
            z = (x % 4 == 0 ? -.17 : x % 4 == 3 ? .17 : 0.);
        if (sc == 9) {
            if ((x / 4) % 4 == 0)
                z = .21 * rnd();
            if ((x / 4) % 4 == 1)
                z += x % 4 < 2 ? .17 : -.17;
        }
        U mask = 255;
        if (sc == 5 || sc == 10) {
            mask = 0;
            for (U j = 0; j < 8; ++j)
                if (sc == 10 ? ((x / 8 + y / 8 + j) % 8 < 2) : (x + 3 * y + 11 * j + 13) % 41 < 27)
                    mask |= 1u << j;
        }
        buf[i] = pack({px, py, z}, float(mask));
        buf[N + i] = {float(.18 * rnd()), float(.18 * rnd()), float(.25 + .75 * u()),
                      float(.05 + .2 * u())};
    }
    return buf;
}

double sq(double x) { return x * x; }
struct Reference {
    vector<D3> color;
    vector<double> gloss, baseGloss;
    vector<D3> baseRGB;
    vector<array<bool, 5>> allowed;
    U taps;
    Reference(const vector<Pt> &buf) : color(N), gloss(N), baseGloss(N), baseRGB(N), allowed(N) {
        taps = U(buf[2 * N].w);
        double z = buf[2 * N].z;
        for (U i = 0; i < N; i++) {
            auto p = xyz(buf[i]);
            auto mat = buf[N + i];
            auto n = unit({mat.x, mat.y, 1.});
            D3 v{};
            for (U j = 0; j < 8; ++j) {
                if (!(U(buf[i].w) & (1u << j)))
                    continue;
                auto c = xyz(buf[2 * N + j]) - p;
                test(inner(n, c) > .25 * (abs(n.x) + abs(n.y)) && c.z > 0, "horizon");
                double weight = 0;
                for (U k = 0; k < taps; ++k) {
                    auto d = c + xyz(buf[2 * N + 16 + k]);
                    weight += inner(n, d) * d.z / sq(inner(d, d));
                }
                v = v + xyz(buf[2 * N + 8 + j]) * weight;
            }
            color[i] = v * (.25 * mat.z / taps);
            D3 axis = unit({.14 * p.x, -.12 * p.y, 1.});
            gloss[i] = mat.w * pow(clamp(inner(n, axis), 0., 1.), 128.);
        }
        for (U y = 0; y < 256; y += 4)
            for (U x = 0; x < 512; x += 4) {
                auto addr = [&](U j) { return (y + j / 4) * 512 + x + j % 4; };
                D3 center = (xyz(buf[addr(0)]) + xyz(buf[addr(15)])) * .5;
                double lo = 1, hi = -1;
                for (U j = 0; j < 16; ++j) {
                    double h = buf[addr(j)].z;
                    lo = min(lo, h);
                    hi = max(hi, h);
                }
                bool whole = true;
                for (U j = 0; j < 16; ++j) {
                    U k = addr(j);
                    D3 p = xyz(buf[k]);
                    double xy = sq(center.x - p.x) + sq(center.y - p.y);
                    double mid = .5 * (lo + hi), chosen = p.z > mid ? hi : lo;
                    double single = xy + sq(mid - p.z), pair = xy + sq(chosen - p.z);
                    double d = z - max(mid, p.z), b = z - max(chosen, p.z);
                    constexpr double eps = 9.8e-6;
                    auto &a = allowed[k];
                    a[0] = 6 * single <= eps * sq(sq(d));
                    a[1] = 6 * pair <= eps * sq(sq(b));
                    whole = whole && a[1];
                    a[3] = 4 * sqrt(single) <= eps * d * d * d;
                    a[4] = 6 * xy <= eps * sq(sq(d));
                }
                for (U j = 0; j < 16; ++j)
                    allowed[addr(j)][2] = whole;
            }
    }
    void check(int sc, string m, const float *data) {
        U bad = 0, mis = 0, reuse = 0;
        double diffuse = 0, highlight = 0, delta = 0, change = 0;
        int mode = int(find(methods.begin(), methods.end(), m) - methods.begin());
        auto dist = [](D3 v) { return max({abs(v.x), abs(v.y), abs(v.z)}); };
        for (U i = 0; i < N; ++i) {
            for (U j = 0; j < 4; j++)
                test(isfinite(data[4 * i + j]), "nonfinite");
            D3 rgb = {data[4 * i], data[4 * i + 1], data[4 * i + 2]};
            double value = abs(data[4 * i + 3]);
            bool shared = signbit(data[4 * i + 3]);
            if (!mode) {
                baseRGB[i] = rgb;
                baseGloss[i] = value;
            }
            reuse += shared;
            const int testFor[] = {-1, -1, 0, 1, 2, 3, 4, -1, 2, -1, 0, 2, -1};
            int testId = testFor[mode];
            mis += shared != (testId >= 0 && allowed[i][testId]);
            double e = dist(rgb - color[i]);
            diffuse = max(diffuse, e);
            highlight = max(highlight, abs(value - gloss[i]));
            delta = max(delta, abs(value - baseGloss[i]));
            change = max(change, dist(rgb - baseRGB[i]));
            bad += e > 1e-5;
        }
        cout << labels[sc] << "," << m << "," << N << "," << taps << "," << reuse << "," << mis
             << "," << diffuse << "," << bad << "," << highlight << "," << delta << "," << change
             << "\n";
        test(!bad || m == "blind", "diffuse error");
        test(highlight < 2e-5 && delta < 2e-5, "highlight error");
    }
};
#include "../shader-probe.hpp"
