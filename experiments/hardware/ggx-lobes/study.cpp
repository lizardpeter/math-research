#include "../shadow-reuse/device.hpp"
#include <cmath>

constexpr U K = 8 * N, inputWords = 4 * (3 * N + 8);
static_assert(N == 131072);
const vector<string> methods = {"standard", "fifth", "merged", "scalar",  "cross",
                                "length",   "frame", "ratio",  "project", "guard"};
const vector<string> labels = {"rough", "satin", "mirror", "mixed", "grazing", "shift", "skew"};
const char *checkColumns =
    "case,method,count,ref_peak,abs_peak,mixed_peak,rms_mixed,bad,tight,negative";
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
    mt19937 gen(27283 + sc);
    auto u = [&]() { return (gen() >> 8) / 16777216.; };
    auto rnd = [&]() { return 2 * u() - 1; };
    bool edge = sc == 4 || sc == 6;
    vector<Pt> buf(3 * N + 8);
    for (int j = 0; j < 8; j++) {
        double phi = j * .7853981634 + (sc == 5 ? .37 : sc == 6 ? .25 : .0);
        buf[3 * N + j] = pack({cos(phi), sin(phi), edge ? .025 : .7 + .6 * u()});
    }
    for (U i = 0; i < N; i++) {
        D3 pos = {.1875 * rnd(), .1875 * rnd(), 0};
        buf[2 * N + i] = pack(pos);
        D3 l = unit(xyz(buf[3 * N + (i % 8)]) - xyz(buf[2 * N + i]));
        D3 v = edge ? unit({-l.x, -l.y, .018 + .025 * u()}) : unit({.8 * rnd(), .8 * rnd(), 1});
        if (sc == 6)
            v = unit(v + D3{.008 * rnd(), .008 * rnd(), .012});
        D3 h = unit(v + l);
        bool smooth = sc == 2 || edge || (sc == 3 && i % 4 == 0);
        double r = sc == 0   ? .50 + .5 * u()
                   : smooth  ? .045 + .075 * u()
                   : sc == 5 ? .05 + .95 * u()
                             : .20 + .25 * u();
        D3 n = {.55 * rnd(), .55 * rnd(), 1};
        if (smooth || sc == 5) {
            double spread = min(.225, (sc == 5 ? 2.5 : .25) * r * r);
            n = h + D3{rnd() * spread, rnd() * spread, 0};
        }
        buf[i] = pack(unit(n), float(r));
        buf[N + i] = pack(v, i % 3 == 0 ? .64f : .04f);
    }
    return buf;
}

double reference(D3 n, D3 v, D3 l, double roughness, double f) {
    double nl = inner(n, l), nv = inner(n, v);
    test(nv > 1e-4 && n.z > 0, "receiver domain");
    if (nl <= 0)
        return 0;
    D3 h = unit(l + v);
    double vh = clamp(inner(v, h), 0., 1.), nh = clamp(inner(n, h), 0., 1.);
    double b = pow(roughness, 4.);
    double den = 1. - nh * nh + b * nh * nh;
    double distribution = b / (acos(-1.) * den * den);
    double mask =
        2. / (sqrt(1. + b * (1. / (nl * nl) - 1.)) + sqrt(1. + b * (1. / (nv * nv) - 1.)));
    double fresnel = f + (1 - f) * pow(1. - vh, 5.);
    return distribution * mask * fresnel / (4. * nv);
}
struct Reference {
    vector<double> target;
    double maxV = 0;
    Reference(const vector<Pt> &buf) : target(K) {
        for (U i = 0; i < N; i++) {
            D3 n = unit(xyz(buf[i])), v = unit(xyz(buf[N + i]));
            for (U j = 0; j < 8; j++) {
                D3 l = unit(xyz(buf[3 * N + j]) - xyz(buf[2 * N + i]));
                double x = reference(n, v, l, buf[i].w, buf[N + i].w);
                test(isfinite(x) && x >= 0, "reference");
                target[j * N + i] = x;
                maxV = max(maxV, x);
            }
        }
    }
    void check(int sc, string m, const float *vals) const {
        U bad = 0, tight = 0, negative = 0;
        double peak = 0, absPeak = 0, sum = 0;
        for (U i = 0; i < K; i++) {
            test(isfinite(vals[i]), "nonfinite lobe");
            double e = abs(vals[i] - target[i]), d = e / (1 + target[i]);
            peak = max(peak, d);
            absPeak = max(absPeak, e);
            sum += d * d;
            bad += d > 1e-3;
            tight += d > 1e-4;
            negative += vals[i] < 0;
        }
        cout << labels[sc] << "," << m << "," << K << "," << maxV << "," << absPeak << "," << peak
             << "," << sqrt(sum / K) << "," << bad << "," << tight << "," << negative << "\n";
    }
};
#include "../shader-probe.hpp"
