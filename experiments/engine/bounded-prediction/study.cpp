#define EXTRA_FIELDS ",evaluated,predicted,unsafe_error"
#include "../cpu.hpp"
constexpr int F = 16, L = 32, N = 4096, G = 4096;
struct Lights {
    float x, y;
};
struct Experiment {
    vector<int> x = vector<int>(N * F), y = x;
    vector<Lights> lights = vector<Lights>(F * L);
    vector<double> ref = vector<double>(F * N);
    vector<float> out = vector<float>(N * F);
    double unsafeError = 0;
    int evaluated = 0;
    // Frame-major history. A prediction never replaces its exact anchor.
    vector<int> hx = vector<int>(N), hy = hx;
    vector<float> value = vector<float>(N), gradX = value, gradY = value;
    bool animate;
    explicit Experiment(string s) : animate(s == "edit") {
        mt19937 rng(s == "repeat" ? 1427 : 56789);
        auto pos = [&]() { return int(rng() % 8193) - 4096; };
        for (int t = 0; t < F; t++) {
            for (int l = 0; l < L; l++)
                lights[t * L + l] = (!t || (animate && t % 4 == 0))
                                        ? Lights{pos() / 4096.f, pos() / 4096.f}
                                        : lights[(t - 1) * L + l];
            for (int i = 0; i < N; i++) {
                bool jump =
                    (s == "spread" && i % 8 == t % 8) || (s == "group" && (i / 8) % 8 == t % 8);
                int d = s == "still" ? 0 : s == "fast" ? 180 : 2;
                int j = t * N + i;
                x[j] = !t || jump ? pos() : x[j - N] + (i & 1 ? d : -d);
                y[j] = !t || jump ? pos() : y[j - N] + (i & 2 ? d : -d);
                for (int l = 0; l < L; l++) {
                    auto b = lights[t * L + l];
                    double u = x[j] / 4096. - b.x, v = y[j] / 4096. - b.y;
                    ref[j] += 1 / (1 + u * u + v * v) / L;
                }
                if (t)
                    unsafeError = max(unsafeError, abs(ref[j] - ref[j - N]));
            }
        }
    }
    void reset() {
        fill(out.begin(), out.end(), -1.f);
        evaluated = 0;
    }
    template <int mode> void execute() {
        const auto grid = _mm256_set1_ps(1.f / 4096);
        const auto one = _mm256_set1_ps(1);
        const auto scale = _mm256_set1_ps(1.f / L);
        for (int t = 0; t < F; t++) {
            for (int i = 0; i < N; i += 8) {
                __m256 base{}, gx{}, gy{};
                int j = t * N + i;
                auto a = _mm256_loadu_si256((__m256i *)&x[j]),
                     b = _mm256_loadu_si256((__m256i *)&y[j]);
                if constexpr (mode) {
                    if (t && !(animate && t % 4 == 0)) {
                        auto ax = _mm256_loadu_si256((__m256i *)&hx[i]),
                             ay = _mm256_loadu_si256((__m256i *)&hy[i]);
                        auto dx = _mm256_sub_epi32(a, ax), dy = _mm256_sub_epi32(b, ay);
                        auto r = _mm256_add_epi32(_mm256_mullo_epi32(dx, dx),
                                                  _mm256_mullo_epi32(dy, dy));
                        auto over =
                            _mm256_cmpgt_epi32(r, _mm256_set1_epi32(mode == 1 ? 9 : 126 * 126));
                        if (_mm256_testz_si256(over, over)) {
                            auto pred = _mm256_loadu_ps(&value[i]);
                            if constexpr (mode == 2) {
                                gx = _mm256_loadu_ps(&gradX[i]);
                                gy = _mm256_loadu_ps(&gradY[i]);
                                auto dot = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(dx), gx),
                                                         _mm256_mul_ps(_mm256_cvtepi32_ps(dy), gy));
                                pred = _mm256_add_ps(pred, _mm256_mul_ps(grid, dot));
                            }
                            _mm256_storeu_ps(&out[j], pred);
                            continue;
                        }
                    }
                }
                evaluated += 8;
                if constexpr (mode) {
                    _mm256_storeu_si256((__m256i *)&hx[i], a);
                    _mm256_storeu_si256((__m256i *)&hy[i], b);
                }
                auto px = _mm256_mul_ps(_mm256_cvtepi32_ps(a), grid),
                     py = _mm256_mul_ps(_mm256_cvtepi32_ps(b), grid);
                base = gx = gy = _mm256_setzero_ps();
                for (int l = 0; l < L; l++) {
                    auto p = lights[t * L + l];
                    auto u = _mm256_sub_ps(px, _mm256_set1_ps(p.x)),
                         v = _mm256_sub_ps(py, _mm256_set1_ps(p.y));
                    auto norm = _mm256_add_ps(_mm256_mul_ps(u, u), _mm256_mul_ps(v, v));
                    auto val = _mm256_div_ps(one, _mm256_add_ps(one, norm));
                    base = _mm256_add_ps(base, val);
                    if constexpr (mode == 2) {
                        auto ss = _mm256_mul_ps(val, val);
                        gx = _mm256_add_ps(gx, _mm256_mul_ps(ss, u));
                        gy = _mm256_add_ps(gy, _mm256_mul_ps(ss, v));
                    }
                }
                base = _mm256_mul_ps(base, scale);
                if constexpr (mode == 2) {
                    gx = _mm256_mul_ps(gx, _mm256_set1_ps(-2.f / L));
                    gy = _mm256_mul_ps(gy, _mm256_set1_ps(-2.f / L));
                }
                if constexpr (mode)
                    _mm256_storeu_ps(&value[i], base);
                if constexpr (mode == 2) {
                    _mm256_storeu_ps(&gradX[i], gx);
                    _mm256_storeu_ps(&gradY[i], gy);
                }
                _mm256_storeu_ps(&out[j], base);
            }
        }
    }
    void run(int m) {
        if (!m)
            execute<0>();
        else if (m == 1)
            execute<1>();
        else
            execute<2>();
    }
    void details() const {
        cout << "," << evaluated << "," << F * N - evaluated << "," << unsafeError;
    }
    pair<size_t, double> verify() const {
        double worst = 0;
        for (size_t i = 0; i < out.size(); i++) {
            double e = abs(out[i] - ref[i]);
            insist(e <= 1. / 1024, "budget");
            worst = max(e, worst);
        }
        return {out.size(), worst};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"still", "slow", "repeat", "fast", "group", "spread", "edit"},
                                {"full", "hold", "tangent"});
}
