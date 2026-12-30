#include "../shadow-reuse/device.hpp"
#include <cmath>
constexpr U K = 2 * N, inputWords = 4 * (3 * N + 25);
static_assert(N == 131072);
#ifdef EXTENDED
const vector<string> methods = {"full", "cone", "budget", "stageVote", "whole"};
const vector<string> labels = {"ring", "random",  "stripe", "fresh",
                               "dark", "outlier", "rise",   "mix"};
#else
const vector<string> methods = {"full",  "cone",      "budget", "lane",     "vote",
                                "order", "orderVote", "stage",  "stageVote"};
const vector<string> labels = {"ring",  "center", "random", "rough", "stripe", "sorted",
                               "point", "four",   "half",   "wide",  "fresh",  "dark"};
#endif
const char *checkColumns =
    "case,method,count,panels,taps,skipped,peak_omitted,mean_omitted,over,fp_peak,total_peak";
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
#ifdef EXTENDED
    const int ids[] = {0, 2, 4, 10, 11, 12, 13, 14};
    sc = ids[sc];
#endif
    bool sorted = sc == 5;
    if (sorted)
        sc = 4;
    mt19937 gen(68815 + sc);
    auto u = [&]() { return (gen() >> 8) / 16777216.; };
    auto rnd = [&]() { return 2 * u() - 1; };
    vector<Pt> buf(3 * N + 25);
    double half = sc == 9 ? .5 : .125;
    int side = sc == 6 ? 1 : sc == 7 ? 2 : 4;
    for (U j = 0; j < 8; ++j) {
        double az = .25 * acos(-1.) * j + (sc == 10 ? .44 : sc == 9 ? .31 : .0);
        double r = (sc == 1 || sc == 10) && j == 0 ? 0 : sc == 9 ? 1.7 : 3.;
        double power = sc == 12 && j == 7 ? 8. : sc == 13 ? .0009 : sc >= 11 ? .00002 : 1.;
        buf[3 * N + j] = pack({r * cos(az), r * sin(az), 4.}, float(power));
    }
    buf[3 * N + 8] = {float(4 * half * half), float(2 * half * half), float(side * side), 0};
    for (int k = 0; k < side * side; k++) {
        double x = (2 * (k % side) + 1.) / side - 1, y = (2 * (k / side) + 1.) / side - 1;
        buf[3 * N + 9 + k] = pack({half * x, half * y, 0});
    }
    for (U i = 0; i < N; i++) {
        U at = sorted ? (i % 4) * (N / 4) + i / 4 : i;
        bool wide = sc == 9;
        double s = .45, tilt = wide ? .18 : .028;
        D3 pos = {s * rnd(), s * rnd(), 0};
        D3 n = unit({tilt * rnd(), tilt * rnd(), 1});
        D3 v = unit({tilt * rnd(), tilt * rnd(), wide ? .18 : 1.});
        bool rough = sc == 3 || (sc >= 11 && sc <= 13) || (sc == 14 && i % 2 == 0) ||
                     ((sc == 4 || sc == 7 || sc == 6) && i % 4 == 0) || (sc == 8 && i % 2 == 0) ||
                     (sc == 2 && u() < .25) || (sc == 10 && u() < .37);
        double r = rough ? .45 + .25 * u() : wide ? .075 + .2 * u() : .09 + .06 * u();
        buf[at] = pack(n, float(r));
        buf[N + at] = pack(v, wide ? .55f : .06f);
        buf[2 * N + at] = pack(pos);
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
    vector<double> one;
    U taps;
    Reference(const vector<Pt> &buf) : one(N * 8) {
        auto info = buf[3 * N + 8];
        taps = U(info.z);
        for (U i = 0; i < N; i++) {
            D3 n = unit(xyz(buf[i])), v = unit(xyz(buf[N + i]));
            for (U j = 0; j < 8; j++) {
                Pt p = buf[3 * N + j];
                D3 c = xyz(p) - xyz(buf[2 * N + i]);
                test(c.z > 0 && inner(c, c) > info.y, "receiver inside panel sphere");
                double sum = 0;
                for (U k = 0; k < taps; k++) {
                    D3 d = c + xyz(buf[3 * N + 9 + k]), l = unit(d);
                    sum += l.z * reference(n, v, l, buf[i].w, buf[N + i].w) / inner(d, d);
                }
                one[8 * i + j] = sum * p.w * info.x / taps;
            }
        }
    }
    void check(int sc, string m, const float *data) const {
        double peak = 0, average = 0, fp = 0, total = 0;
        U over = 0, skipped = 0;
        for (U i = 0; i < N; i++) {
            double value = data[2 * i], bits = data[2 * i + 1];
            test(isfinite(value) && value >= 0 && bits >= 0 && bits <= 255 && floor(bits) == bits,
                 "invalid output");
            double missed = 0, kept = 0;
            for (U j = 0; j < 8; ++j) {
                double x = one[i * 8 + j];
                if (U(bits) & (1u << j)) {
                    skipped++;
                    missed += x;
                } else
                    kept += x;
            }
            peak = max(peak, missed);
            average += missed;
            over += missed > 1e-4;
            fp = max(fp, abs(value - kept) / (1 + kept));
            total = max(total, abs(value - kept - missed));
        }
        cout << labels[sc] << "," << m << "," << N << "," << 8 * N << "," << taps << "," << skipped
             << "," << peak << "," << average / N << "," << over << "," << fp << "," << total
             << "\n";
        test(over == 0, "skipped energy");
        test(fp < 2e-4, "kept energy");
    }
};
#include "../shader-probe.hpp"
