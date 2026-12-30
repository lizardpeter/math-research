#include "../shadow-reuse/device.hpp"
#include <cmath>
constexpr U K = N, inputWords = 4 * N;
static_assert(N == 131072);
const vector<string> methods = {"divide", "cube",  "power",  "poly5",
                                "poly7",  "poly9", "poly11", "split9"};
const vector<string> labels = {"one", "forward", "eight", "long", "varied"};
const char *checkColumns = "case,method,count,terms,peak,mean,bad";
struct Scan {
    float x, delta, n, padding;
};

vector<Scan> generate(int sc) {
    vector<Scan> buf(N);
    mt19937 gen(47217 + sc);
    auto unit = [&]() { return (gen() >> 8) / 16777216.f; };
    for (U i = 0; i < N; i++) {
        float t = float(i) / float(N - 1);
        if (sc < 2)
            buf[i] = {sc == 0 ? 2 * t - 1 : .85f + .15f * t, 0, 1, 0};
        else {
            float start = 2 * unit() - 1, end = 2 * unit() - 1;
            int n = sc == 2 ? 8 : sc == 3 ? 32 : 1 + gen() % 32;
            buf[i] = {start, (end - start) / max(1, n - 1), float(n), 0};
        }
    }
    return buf;
}

struct Reference {
    vector<double> expected;
    U terms = 0;
    Reference(const vector<Scan> &buf) : expected(N) {
        for (U i = 0; i < N; ++i) {
            auto r = buf[i];
            double sum = 0;
            for (U k = 0; k < U(r.n); k++) {
                double x = clamp(double(r.x) + double(r.delta) * k, -1., 1.);
                sum += .91 / (4 * acos(-1.) * pow(1.09 - .6 * x, 1.5));
                terms++;
            }
            expected[i] = sum / r.n;
        }
    }
    void check(int sc, string m, const float *data) const {
        double peak = 0, total = 0;
        U bad = 0;
        for (U i = 0; i < N; i++) {
            test(isfinite(data[i]) && data[i] > 0, "positive phase function");
            double e = abs(data[i] / expected[i] - 1);
            peak = max(peak, e);
            total += e;
            bad += e > 1e-4;
        }
        cout << labels[sc] << "," << m << "," << N << "," << terms << "," << peak << ","
             << total / N << "," << bad << "\n";
        test(!bad || m == "poly5" || m == "poly7", "relative error");
    }
};
#include "../shader-probe.hpp"
