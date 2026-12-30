#include "../cpu.hpp"

constexpr int B = 63;
struct V {
    __m256 x;
    V() = default;
    V(float f) : x(_mm256_set1_ps(f)) {}
    V(__m256 a) : x(a) {}
    friend V operator*(V a, V b) { return _mm256_mul_ps(a.x, b.x); }
    friend V operator+(V a, V b) { return _mm256_add_ps(a.x, b.x); }
};
template <class T> struct Matrix {
    T m[12];
};
struct Joint {
    int a, b;
    float w, local[2][3];
};
template <class T>
void compose(Matrix<T> &result, const Matrix<T> &parent, const Matrix<T> &child) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++) {
            T v = parent.m[4 * r] * child.m[c] + parent.m[4 * r + 1] * child.m[4 + c] +
                  parent.m[4 * r + 2] * child.m[8 + c];
            result.m[4 * r + c] = c == 3 ? v + parent.m[4 * r + 3] : v;
        }
}
template <class T> T skin(const Matrix<T> *pose, const Joint &v, int r) {
    auto eval = [&](int i, int j) {
        const auto *m = pose[i].m + 4 * r;
        return m[0] * T(v.local[j][0]) + m[1] * T(v.local[j][1]) + m[2] * T(v.local[j][2]) + m[3];
    };
    return eval(v.a, 0) * T(v.w) + eval(v.b, 1) * T(1 - v.w);
}
struct Experiment {
    int n, verts;
    vector<Joint> mesh;
    vector<Matrix<float>> input;
    vector<Matrix<V>> packets;
    vector<float> result;
    vector<double> ref;
    int parent[B];
    void pack(int first, Matrix<V> *out) {
        for (int i = 0; i < B; i++)
            for (int j = 0; j < 12; j++) {
                auto f = [&](int c) { return input[(first + c) * B + i].m[j]; };
                out[i].m[j] = _mm256_setr_ps(f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7));
            }
    }

    explicit Experiment(string name) {
        n = name == "tail" ? 19 : name == "crowd" ? 2048 : 512;
        verts = name == "bones" ? 8 : name == "dense" ? 1024 : 128;
        mesh.resize(verts);
        input.resize(n * B);
        packets.resize(n / 8 * B);
        result.resize(n * verts * 3);
        ref.resize(result.size());
        mt19937 gen(name == "repeat" ? 14333 : 45171);
        auto f = [&]() { return (int(gen() % 2001) - 1000) / 1000.f; };
        for (int i = 1; i < B; i++)
            parent[i] = name == "chain" ? i - 1 : (i - 1) / 2;
        for (auto &v : mesh) {
            v.a = gen() % B;
            v.b = gen() % B;
            v.w = float(gen() % 257) / 256;
            for (auto &p : v.local)
                for (auto &x : p)
                    x = f();
        }
        for (auto &p : input) {
            float angle = f() * .3f;
            int a = gen() % 3, b = (a + 1) % 3, c = (a + 2) % 3;
            for (int j = 0; j < 3; j++)
                p.m[4 * j + 3] = f() * .2f;
            p.m[4 * a + a] = 1;
            p.m[4 * b + b] = p.m[4 * c + c] = cosf(angle);
            p.m[4 * b + c] = -sinf(angle);
            p.m[4 * c + b] = sinf(angle);
        }
        for (int i = 0; i + 7 < n; i += 8)
            pack(i, packets.data() + i / 8 * B);
        // Reference applies each local transform along the entire ancestor
        // path, never materializing a composed matrix.
        for (int c = 0; c < n; c++)
            for (int i = 0; i < verts; i++) {
                auto &v = mesh[i];
                for (int side = 0; side < 2; side++) {
                    auto p = v.local[side];
                    array<double, 3> xyz{p[0], p[1], p[2]};
                    for (int j = side ? v.b : v.a;; j = parent[j]) {
                        const auto m = input[c * B + j].m;
                        auto prev = xyz;
                        for (int d = 0; d < 3; d++) {
                            xyz[d] = m[4 * d + 3];
                            for (int h = 0; h < 3; h++)
                                xyz[d] += m[4 * d + h] * prev[h];
                        }
                        if (!j)
                            break;
                    }
                    for (int d = 0; d < 3; d++)
                        ref[(c * verts + i) * 3 + d] += xyz[d] * (side ? 1. - v.w : v.w);
                }
            }
    }
    void reset() { fill(result.begin(), result.end(), NAN); }
    void run(int m) {
        int c = 0;
        if (m)
            for (; c + 7 < n; c += 8) {
                Matrix<V> local[B], world[B];
                if (m == 1)
                    pack(c, local);
                auto p = m == 1 ? local : packets.data() + c / 8 * B;
                world[0] = p[0];
                for (int j = 1; j < B; j++)
                    compose(world[j], world[parent[j]], p[j]);
                for (int i = 0; i < verts; i++)
                    for (int r = 0; r < 3; r++) {
                        alignas(32) float row[8];
                        _mm256_store_ps(row, skin(world, mesh[i], r).x);
                        for (int j = 0; j < 8; j++)
                            result[((c + j) * verts + i) * 3 + r] = row[j];
                    }
            }
        for (; c < n; c++) {
            Matrix<float> world[B];
            auto p = input.data() + c * B;
            world[0] = p[0];
            for (int j = 1; j < B; j++)
                compose(world[j], world[parent[j]], p[j]);
            for (int i = 0; i < verts; i++)
                for (int r = 0; r < 3; r++)
                    result[(c * verts + i) * 3 + r] = skin(world, mesh[i], r);
        }
    }
    pair<size_t, double> verify() const {
        double worst = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            double e = abs(result[i] - ref[i]);
            insist(e <= .0001, "skin deviation");
            worst = max(worst, e);
        }
        return {ref.size(), worst};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"tail", "bones", "tree", "repeat", "chain", "dense", "crowd"},
                                {"one", "pack", "resident"});
}
