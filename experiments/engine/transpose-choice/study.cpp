#define EXTRA_FIELDS ",stride,repeats,block"
#include "../cpu.hpp"
struct Experiment {
    int n, stride, repeats, selected = 0;
    vector<U> data, out;
    explicit Experiment(string s)
        : n(stoi(s)), stride(n + (s.back() == 'p' ? 16 : 0)), repeats(max(1, 262144 / (n * n))),
          data(stride * n), out(stride * n) {
        mt19937 rng(1596 + n);
        for (auto &x : data)
            x = rng();
    }
    void reset() { fill(out.begin(), out.end(), 0xdeadbeefu); }
    static void kernel(const U *a, U *b, int ld) {
        __m256i rows[8], p[8], q[8];
        for (int i = 0; i < 8; i++)
            rows[i] = _mm256_loadu_si256((const __m256i *)(a + ld * i));
        for (int i = 0; i < 8; i += 2) {
            p[i] = _mm256_unpacklo_epi32(rows[i], rows[i + 1]);
            p[i + 1] = _mm256_unpackhi_epi32(rows[i], rows[i + 1]);
        }
        for (int i = 0; i < 8; i += 4) {
            q[i] = _mm256_unpacklo_epi64(p[i], p[i + 2]);
            q[i + 1] = _mm256_unpackhi_epi64(p[i], p[i + 2]);
            q[i + 2] = _mm256_unpacklo_epi64(p[i + 1], p[i + 3]);
            q[i + 3] = _mm256_unpackhi_epi64(p[i + 1], p[i + 3]);
        }
        for (int i = 0; i < 4; i++) {
            _mm256_storeu_si256((__m256i *)(b + i * ld),
                                _mm256_permute2x128_si256(q[i], q[i + 4], 0x20));
            _mm256_storeu_si256((__m256i *)(b + (4 + i) * ld),
                                _mm256_permute2x128_si256(q[i], q[i + 4], 0x31));
        }
    }
    __declspec(noinline) void transpose(int block) {
        if (!block) {
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    out[j * stride + i] = data[i * stride + j];
            return;
        }
        for (int y = 0; y < n; y += block)
            for (int x = 0; x < n; x += block)
                for (int i = y; i < min(y + block, n); i += 8)
                    for (int j = x; j < min(x + block, n); j += 8)
                        kernel(&data[i * stride + j], &out[j * stride + i], stride);
    }
    void run(int m) {
        int size[] = {0, n, 16, 32, 64};
        selected = m == 5 ? (n <= 256 ? n : 32) : size[m];
        for (int i = 0; i < repeats; i++)
            transpose(selected);
    }
    void details() const { cout << "," << stride << "," << repeats << "," << selected; }
    pair<size_t, double> verify() const {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < stride; j++)
                insist(out[i * stride + j] == (j < n ? data[j * stride + i] : 0xdeadbeefu),
                       "transpose");
        return {out.size(), 0};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"64", "128", "192", "256", "384", "512", "512p", "768", "1024",
                                 "1024p", "1536", "2048", "2048p"},
                                {"plain", "strip", "b16", "b32", "b64", "choose"});
}
