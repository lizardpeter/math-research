#define EXTRA_FIELDS ",evaluated,predicted,full_frames,unsafe_error"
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
    int evaluated = 0, fullFrames = 0;
    // Frame-major history. A prediction never replaces its exact anchor.
    vector<int> hx = vector<int>(N), hy = hx;
    vector<float> value = vector<float>(N), gradX = value, gradY = value;
    bool animate;
    explicit Experiment(string s) : animate(s == "edit") {
        mt19937 rng(s == "repeat" ? 9111 : 40571);
        auto pos = [&]() { return int(rng() % 8193) - 4096; };
        for (int t = 0; t < F; t++) {
            for (int l = 0; l < L; l++)
                lights[t * L + l] = (!t || (animate && t % 4 == 0))
                                        ? Lights{pos() / 4096.f, pos() / 4096.f}
                                        : lights[(t - 1) * L + l];
            for (int i = 0; i < N; i++) {
                bool spike = s == "spread" || (s == "burst" && t >= 6 && t < 10) ||
                             (s == "flip" && t % 2 == 1) || (s == "alias" && (i / 8) % 16 != 0) ||
                             (s == "foil" && (i / 8) % 16 != ((i / 128) * 5 + t * 7) % 16);
                bool jump = (spike && i % 8 == t % 8) || (s == "group" && (i / 8) % 8 == t % 8);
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
        fullFrames = 0;
    }
    static __m256i displacement(const int *first, const int *second) {
        auto a = _mm256_loadu_si256((const __m256i *)first);
        auto b = _mm256_loadu_si256((const __m256i *)second);
        auto d = _mm256_sub_epi32(a, b);
        return _mm256_mullo_epi32(d, d);
    }
    template <int quality> bool quiet(int t) const {
        if (!t)
            return true; // First frame builds the cache, even on bad inputs.
        constexpr int stride = quality == 3 ? 1 : 16;
        int offset = quality == 2 ? (t * 7) % 16 : 0;
        int quietCount = 0;
        for (int k = 0; k < N / (8 * stride); k++) {
            int sample = quality == 4 ? (k * 5 + t * 7) % 16 : offset;
            int i = 8 * (k * stride + sample);
            int j = t * N + i;
            auto r =
                _mm256_add_epi32(displacement(&x[j], &x[j - N]), displacement(&y[j], &y[j - N]));
            auto over = _mm256_cmpgt_epi32(r, _mm256_set1_epi32(126 * 126));
            quietCount += _mm256_testz_si256(over, over);
        }
        return quietCount * 2 >= N / (8 * stride);
    }
    template <int mode> __declspec(noinline) void frame(int t, bool previous) {
        const auto grid = _mm256_set1_ps(1.f / 4096);
        const auto one = _mm256_set1_ps(1);
        const auto scale = _mm256_set1_ps(1.f / L);
        if constexpr (!mode)
            fullFrames++;
        for (int i = 0; i < N; i += 8) {
            __m256 base{}, gx{}, gy{};
            int j = t * N + i;
            auto a = _mm256_loadu_si256((__m256i *)&x[j]), b = _mm256_loadu_si256((__m256i *)&y[j]);
            if constexpr (mode) {
                if (previous && !(animate && t % 4 == 0)) {
                    auto ax = _mm256_loadu_si256((__m256i *)&hx[i]),
                         ay = _mm256_loadu_si256((__m256i *)&hy[i]);
                    auto dx = _mm256_sub_epi32(a, ax), dy = _mm256_sub_epi32(b, ay);
                    auto r =
                        _mm256_add_epi32(_mm256_mullo_epi32(dx, dx), _mm256_mullo_epi32(dy, dy));
                    auto over = _mm256_cmpgt_epi32(r, _mm256_set1_epi32(126 * 126));
                    if (_mm256_testz_si256(over, over)) {
                        auto pred = _mm256_loadu_ps(&value[i]);
                        if constexpr (mode) {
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
                if constexpr (mode) {
                    auto ss = _mm256_mul_ps(val, val);
                    gx = _mm256_add_ps(gx, _mm256_mul_ps(ss, u));
                    gy = _mm256_add_ps(gy, _mm256_mul_ps(ss, v));
                }
            }
            base = _mm256_mul_ps(base, scale);
            if constexpr (mode) {
                gx = _mm256_mul_ps(gx, _mm256_set1_ps(-2.f / L));
                gy = _mm256_mul_ps(gy, _mm256_set1_ps(-2.f / L));
            }
            if constexpr (mode)
                _mm256_storeu_ps(&value[i], base);
            if constexpr (mode) {
                _mm256_storeu_ps(&gradX[i], gx);
                _mm256_storeu_ps(&gradY[i], gy);
            }
            _mm256_storeu_ps(&out[j], base);
        }
    }

    template <int quality, bool confirm = false> void route() {
        bool previous = false, ready = true;
        for (int t = 0; t < F; t++) {
            bool good = quiet<quality>(t);
            bool use = good && (!confirm || ready);
            ready = good;
            if (use)
                frame<2>(t, previous);
            else
                frame<0>(t, false);
            previous = use;
        }
    }
    void run(int m) {
        if (m == 0) {
            for (int t = 0; t < F; t++)
                frame<0>(t, false);
        } else if (m == 1) {
            for (int t = 0; t < F; t++)
                frame<2>(t, t != 0);
        } else if (m == 2)
            route<1>();
        else if (m == 3)
            route<2>();
        else if (m == 4)
            route<3>();
        else if (m == 5)
            route<2, true>();
        else if (m == 6)
            route<4, true>();
        else
            route<3, true>();
    }
    void details() const {
        cout << "," << evaluated << "," << F * N - evaluated << "," << fullFrames << ","
             << unsafeError;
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
    return runSuite<Experiment>(
        argc, argv,
        {"slow", "repeat", "fast", "group", "spread", "burst", "flip", "alias", "foil", "edit"},
        {"full", "tangent", "fixed", "rotate", "scan", "confirm", "balanced", "allConfirm"});
}
