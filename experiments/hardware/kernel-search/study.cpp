#include "../shadow-reuse/device.hpp"
#include <cmath>
constexpr U K = 4 * N, inputWords = 4 * (2 * N + 32);
static_assert(N == 512 * 256);
vector<string> readManifest() {
    vector<string> names;
    ifstream file("names.txt");
    for (string m; file >> m;)
        names.push_back(m);
    if (names.empty())
        throw runtime_error("missing manifest");
    return names;
}
const vector<string> methods = readManifest();
const vector<string> labels = {"flat",   "moving", "scatter", "near",
                               "offset", "sparse", "ragged",  "noise"};
const char *checkColumns =
    "case,method,count,taps,diffuse_peak,over,highlight_peak,highlight_delta,reference_change";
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
    mt19937 engine(55329 + sc);
    auto u = [&]() { return (engine() >> 8) / 16777216.; };
    auto rnd = [&]() { return 2 * u() - 1; };
    for (int j = 0; j < 8; j++) {
        double angle = j * acos(-1.) * .25 + (sc == 1 ? .42 : sc >= 4 ? .71 : 0.);
        double h = sc == 3 ? 1.4 : sc == 7 ? 3.6 + .125 * j : 4.;
        buf[2 * N + j] = pack({1.2 * cos(angle) + (sc == 4 ? .45 : 0), 1.2 * sin(angle), h}, 16);
        buf[2 * N + 8 + j] = pack({.6 + .4 * cos(angle), .6 + .4 * sin(angle), .2 + .1 * j});
    }
    for (int k = 0; k < 16; k++)
        buf[2 * N + 16 + k] = pack({.125 * (k % 4) - .1875, .125 * (k / 4) - .1875, 0});
    for (U i = 0; i < N; i++) {
        int x = i % 512, y = i / 512;
        double px = (x - 255.5) / 256., py = (y - 127.5) / 256.;
        double z = sc == 0 || sc == 3 ? 0.
                   : sc == 7          ? .21 * rnd()
                                      : .07 * sin(px * 7) * cos(py * 6);
        U mask = 255;
        if (sc == 1 || sc == 4) {
            mask = 0;
            for (U j = 0; j < 8; j++)
                if (sc == 1 ? (x + 3 * y + 11 * j + 13) % 41 < 27 : ((x / 8 + y / 8 + j) % 8 < 2))
                    mask |= 1u << j;
        }
        if (sc == 2) {
            U j = engine() % 8;
            mask = (1u << j) | (1u << ((j + 1 + engine() % 7) % 8));
        }
        if (sc == 5)
            mask = ((i / 128) % 9 == 0) ? 0u : 1u << (engine() % 8);
        if (sc == 6)
            mask = i % 32 == 0 ? 255u : (i % 2 ? 1u << (engine() % 8) : 0u);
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
    U taps;
    Reference(const vector<Pt> &buf) : color(N), gloss(N), baseGloss(N), baseRGB(N) {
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
    }
    void check(int sc, string m, const float *data) {
        U bad = 0;
        double diffuse = 0, highlight = 0, delta = 0, change = 0;
        int mode = int(find(methods.begin(), methods.end(), m) - methods.begin());
        auto dist = [](D3 v) { return max({abs(v.x), abs(v.y), abs(v.z)}); };
        for (U i = 0; i < N; ++i) {
            for (U j = 0; j < 4; j++)
                test(isfinite(data[4 * i + j]), "nonfinite");
            D3 rgb = {data[4 * i], data[4 * i + 1], data[4 * i + 2]};
            double value = abs(data[4 * i + 3]);
            test(!signbit(data[4 * i + 3]), "unexpected sign");
            if (!mode) {
                baseRGB[i] = rgb;
                baseGloss[i] = value;
            }
            double e = dist(rgb - color[i]);
            diffuse = max(diffuse, e);
            highlight = max(highlight, abs(value - gloss[i]));
            delta = max(delta, abs(value - baseGloss[i]));
            change = max(change, dist(rgb - baseRGB[i]));
            bad += e > 1e-5;
        }
        cout << labels[sc] << "," << m << "," << N << "," << taps << "," << diffuse << "," << bad
             << "," << highlight << "," << delta << "," << change << "\n";
        test(!bad, "diffuse error");
        test(highlight < 2e-5 && delta < 2e-5, "highlight error");
    }
};
#include "../shader-probe.hpp"
