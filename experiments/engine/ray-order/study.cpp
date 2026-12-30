#include "../cpu.hpp"
constexpr int N = 8192;
struct Ray {
    int x, y, dx, dy;
};
struct Box {
    int x, y, z, u, v, w;
};
struct Hit {
    int id = 1 << 20;
    float t = 2048;
};
Box join(Box a, Box b) {
    return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z),
            max(a.u, b.u), max(a.v, b.v), max(a.w, b.w)};
}
struct Experiment {
    vector<Box> nodes = vector<Box>(2048);
    vector<Ray> input = vector<Ray>(N);
    vector<Hit> answer = vector<Hit>(N), ref = vector<Hit>(N);
    vector<int> order = vector<int>(N);
    int counts[16384];
    void make(int k, int x, int y, int z, int depth, mt19937 &gen) {
        if (k >= 1024) {
            nodes[k] = {32 * x + int(gen() % 9),        32 * y + int(gen() % 11),
                        100 * z + int(gen() % 27) + 15, 32 * x + 19 + int(gen() % 9),
                        32 * y + 17 + int(gen() % 12),  100 * z + 58 + int(gen() % 25)};
            return;
        }
        int d = depth < 8 ? (8 >> (depth / 2)) : 0;
        make(k * 2, x, y, z, depth + 1, gen);
        make(k * 2 + 1, x + (depth % 2 == 0 ? d : 0), y + (depth % 2 ? d : 0),
             z + (depth == 8   ? 2
                  : depth == 9 ? 1
                               : 0),
             depth + 1, gen);
        nodes[k] = join(nodes[2 * k], nodes[2 * k + 1]);
    }
    explicit Experiment(string s) {
        mt19937 gen(8717), r(s == "repeat" ? 20273 : 17041);
        make(1, 0, 0, 0, 0, gen);
        for (int i = 0; i < N; i++) {
            int x = (i % 128) * 4 + 1, y = (i / 128) * 8 + 1;
            auto vel = [&]() {
                int v = 1 << (r() % 4);
                return r() % 2 ? v : -v;
            };
            int dx = vel(), dy = vel();
            if (s == "pinhole")
                x = y = 256;
            if (s == "coherent" || s == "scramble")
                dx = dy = 1;
            if (s == "miss") {
                x += 512;
                dx = 1;
            }
            input[i] = {x, y, dx, dy};
        }
        if (s != "coherent")
            shuffle(input.begin(), input.end(), r);
        for (int i = 0; i < N; i++) {
            auto a = input[i];
            for (int j = 1024; j < 2048; j++) {
                auto b = nodes[j];
                // Parameter is z. Distances multiplied by 8 are exact integers.
                int ax = (b.x - a.x) * 64 / a.dx, bx = (b.u - a.x) * 64 / a.dx;
                int ay = (b.y - a.y) * 64 / a.dy, by = (b.v - a.y) * 64 / a.dy;
                int lo = max({min(ax, bx), min(ay, by), b.z * 8});
                int hi = min({max(ax, bx), max(ay, by), b.w * 8});
                if (lo <= hi && lo < ref[i].t * 8)
                    ref[i] = {j, lo * .125f};
            }
        }
    }
    void reset() { fill(answer.begin(), answer.end(), Hit{-1, -1}); }
    static int key(Ray a, int kind) {
        int id = ((a.y / 32) & 15) * 16 + ((a.x / 32) & 15);
        auto tag = [](int v) {
            return (v < 0 ? 4 : 0) + int(v == 2 || v == -2) + 2 * int(abs(v) == 4) +
                   3 * int(abs(v) == 8);
        };
        int dir = tag(a.dx) * 8 + tag(a.dy);
        return kind == 2 ? id : kind == 3 ? dir : id * 64 + dir;
    }
    void scalar(int ray) {
        auto a = input[ray];
        Hit h;
        int stack[16] = {1}, n = 1;
        float sx = 8.f / a.dx, sy = 8.f / a.dy;
        while (n) {
            int k = stack[--n];
            auto b = nodes[k];
            float x0 = (b.x - a.x) * sx, x1 = (b.u - a.x) * sx, y0 = (b.y - a.y) * sy,
                  y1 = (b.v - a.y) * sy;
            float lo = max(float(b.z), max(min(x0, x1), min(y0, y1)));
            float hi = min(float(b.w), min(max(x0, x1), max(y0, y1)));
            if (lo > hi || lo >= h.t)
                continue;
            if (k >= 1024)
                h = {k, lo};
            else {
                stack[n++] = k * 2 + 1;
                stack[n++] = k * 2;
            }
        }
        answer[ray] = h;
    }
    template <bool sorted> void packets() {
        for (int i = 0; i < N; i += 8) {
            float x[8], y[8], u[8], v[8];
            for (int j = 0; j < 8; j++) {
                auto a = input[sorted ? order[i + j] : i + j];
                x[j] = float(a.x);
                y[j] = float(a.y);
                u[j] = 8.f / a.dx;
                v[j] = 8.f / a.dy;
            }
            auto X = _mm256_loadu_ps(x), Y = _mm256_loadu_ps(y), U0 = _mm256_loadu_ps(u),
                 V0 = _mm256_loadu_ps(v);
            __m256 best = _mm256_set1_ps(2048), hit = _mm256_set1_ps(1 << 20);
            int stack[16] = {1}, n = 1;
            while (n) {
                int k = stack[--n];
                auto &b = nodes[k];
                auto dist = [](int end, __m256 a, __m256 d) {
                    return _mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(float(end)), a), d);
                };
                auto a = dist(b.x, X, U0), c = dist(b.u, X, U0), p = dist(b.y, Y, V0),
                     q = dist(b.v, Y, V0);
                auto lo = _mm256_max_ps(_mm256_set1_ps(float(b.z)),
                                        _mm256_max_ps(_mm256_min_ps(a, c), _mm256_min_ps(p, q)));
                auto hi = _mm256_min_ps(_mm256_set1_ps(float(b.w)),
                                        _mm256_min_ps(_mm256_max_ps(a, c), _mm256_max_ps(p, q)));
                auto active = _mm256_and_ps(_mm256_cmp_ps(lo, hi, _CMP_LE_OQ),
                                            _mm256_cmp_ps(lo, best, _CMP_LT_OQ));
                if (!_mm256_movemask_ps(active))
                    continue;
                if (k >= 1024) {
                    hit = _mm256_blendv_ps(hit, _mm256_set1_ps(float(k)), active);
                    best = _mm256_blendv_ps(best, lo, active);
                } else {
                    stack[n++] = k * 2 + 1;
                    stack[n++] = k * 2;
                }
            }
            _mm256_storeu_ps(x, hit);
            _mm256_storeu_ps(y, best);
            for (int j = 0; j < 8; j++)
                answer[sorted ? order[i + j] : i + j] = {int(x[j]), y[j]};
        }
    }
    void run(int m) {
        if (!m)
            for (int i = 0; i < N; i++)
                scalar(i);
        else if (m == 1)
            packets<false>();
        else {
            int size = m == 2 ? 256 : m == 3 ? 64 : 16384;
            fill_n(counts, size, 0);
            for (auto a : input)
                counts[key(a, m)]++;
            int start = 0;
            for (int i = 0; i < size; i++) {
                int k = counts[i];
                counts[i] = start;
                start += k;
            }
            for (int i = 0; i < N; i++)
                order[counts[key(input[i], m)]++] = i;
            packets<true>();
        }
    }
    pair<int, double> verify() const {
        for (int i = 0; i < N; i++)
            insist(answer[i].id == ref[i].id && answer[i].t == ref[i].t, "closest hit");
        return {N, 0};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"coherent", "scramble", "mixed", "repeat", "pinhole", "miss"},
                                {"scalar", "avx", "origin", "direction", "both"});
}
