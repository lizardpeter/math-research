#include "../shadow-reuse/device.hpp"
#include <cmath>
constexpr U K = N, inputWords = 23 * N;
static_assert(N == 131072);
const vector<string> methods = {"march", "ratio",    "unroll", "closed", "parts",
                                "wide",  "constant", "ends",   "fixed",  "fixedRatio",
                                "all",   "hybrid",   "vote"};
const vector<string> labels = {"clear", "block", "dither", "soft",  "flat",
                               "dense", "mixed", "border", "patch", "tiles"};
const char *checkColumns = "case,method,count,changes,stops,peak,mean,bad";
vector<float> generate(int sc) {
    vector<float> input(inputWords);
    mt19937 gen(11343 + min(sc, 8));
    auto random01 = [&]() { return (gen() >> 8) / 16777216.f; };
    for (U i = 0; i < N; ++i) {
        int type = sc == 6 ? int(i % 4) : sc;
        if (sc >= 8)
            type = i % 4 == 0 ? 5 : 3;
        U dst = sc == 9 ? (i % 4) * (N / 4) + i / 4 : i;
        float a = .006f + .049f * random01();
        float h = .13f * (random01() - .5f);
        float b = .001f + .007f * random01();
        if (type == 4)
            h = i % 3 == 0 ? 0.f : .00004f * (random01() - .5f);
        if (type == 5) {
            a = .98f;
            h = .003f * (random01() - .5f);
        }
        if (type == 7)
            h = (i % 2 == 0 ? 1.f : -1.f) * (.0099f + .0002f * random01());
        input[dst] = a;
        input[N + dst] = h;
        input[2 * N + dst] = b;
        U start = 3 + gen() % 5, stop = 12 + gen() % 6;
        float sky = .3f + .7f * random01();
        for (U k = 0; k < 20; ++k) {
            float v = sky;
            if (type == 1 || type == 4 || type == 7)
                v = (k >= start && k < stop) ? 0.f : sky;
            if (type == 2)
                v = (gen() & 1) ? sky : 0.f;
            if (type == 3 || type == 5)
                v = random01();
            input[(k + 3) * N + dst] = v;
        }
    }
    return input;
}

struct Reference {
    vector<double> target;
    U changes = 0, stops = 0;
    Reference(const vector<float> &s) : target(K) {
        for (U i = 0; i < N; i++) {
            double a = s[i], h = s[N + i], b = s[2 * N + i];
            double total = 0, sum = 0;
            for (U k = 0; k < 20; k++) {
                double depth = b + a * exp(-double(k) * h);
                double v = s[(3 + k) * N + i];
                if (k && v != s[(2 + k) * N + i])
                    ++changes;
                sum += v * exp(-total) * (-expm1(-depth));
                total += depth;
                if (exp(-total) < .01) {
                    ++stops;
                    break;
                }
            }
            test(sum >= 0 && sum <= 1, "reference energy");
            target[i] = sum;
        }
    }
    void check(int sc, string m, const float *data) const {
        double peak = 0, err = 0;
        U bad = 0;
        for (U i = 0; i < K; i++) {
            double e = abs(data[i] - target[i]);
            test(isfinite(e), "nonfinite result");
            peak = max(peak, e);
            err += e;
            bad += e > 1e-5;
        }
        cout << labels[sc] << "," << m << "," << K << "," << changes << "," << stops << "," << peak
             << "," << err / K << "," << bad << "\n";
        test(!bad || m == "ends", "accuracy");
    }
};
#include "../shader-probe.hpp"
