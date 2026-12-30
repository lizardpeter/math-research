#define EXTRA_FIELDS ",entries,omitted"
#include "../cpu.hpp"
constexpr int C = 256, F = 5;
struct Light {
    int x, y, z;
    U data;
};
struct alignas(64) Record {
    Light l;
    int dx, dy, dz;
    U state[9];
};
struct Experiment {
    int n;
    vector<Record> entities;
    vector<Light> origin;
    vector<Light> hot;
    vector<int> xs, ys, zs;
    vector<U> parts;
    vector<vector<int>> list = vector<vector<int>>(C);
    vector<vector<Light>> local = vector<vector<Light>>(C);
    vector<int> image = vector<int>(F * C * 24), ref = vector<int>(F * C * 24);
    int omitted = 0, entries = 0;
    bool dropout;
    static int pos(int cell, int sample, int a) {
        int block = (cell >> (3 * a)) & 7;
        return 32 * block + 8 + 16 * ((sample >> a) & 1);
    }
    Light at(int i, int t) const {
        auto &e = entities[i];
        auto p = origin[i];
        return {(p.x + t * e.dx + 256) & 255, (p.y + t * e.dy + 256) & 255,
                (p.z + t * e.dz + 128) & 127, p.data};
    }
    bool absent(int i, int t) const { return ((i * 17 + t * 7) & 31) < (dropout ? 30 : 2); }
    explicit Experiment(string name)
        : n(name == "tiny"   ? 96
            : name == "many" ? 4096
                             : 1024),
          dropout(name == "missing") {
        mt19937 gen(name == "repeat" ? 3337 : 21739);
        entities.resize(n);
        hot.resize(n);
        xs.resize(n);
        ys.resize(n);
        zs.resize(n);
        parts.resize(n);
        for (int i = 0; i < n; i++) {
            U r = name == "large" ? 60 : 12 + gen() % 16;
            auto &e = entities[i];
            e.l = {int(gen() % 256), int(gen() % 256), int(gen() % 128),
                   r | ((gen() & 0x070707u) << 8)};
            origin.push_back(e.l);
            e.dx = int(gen() % 17) - 8;
            e.dy = int(gen() % 17) - 8;
            e.dz = int(gen() % 17) - 8;
        }
        for (int j = 0; j < C; j++) {
            list[j].reserve(n);
            local[j].reserve(n);
        }
        // All lights per sample, no cluster bounds or cached fields.
        for (int t = 0; t < F; t++)
            for (int i = 0; i < n; i++) {
                if (absent(i, t))
                    continue;
                Light l = at(i, t);
                for (int c = 0; c < C; c++)
                    for (int p = 0; p < 8; p++) {
                        int64_t x = pos(c, p, 0) - l.x, y = pos(c, p, 1) - l.y,
                                z = pos(c, p, 2) - l.z, r = l.data & 255;
                        auto weight = max<int64_t>(0, r * r - x * x - y * y - z * z);
                        for (int a = 0; a < 3; a++)
                            ref[(t * C + c) * 24 + a * 8 + p] +=
                                int(weight * ((l.data >> (8 * a + 8)) & 255));
                    }
            }
    }
    void reset() {
        fill(image.begin(), image.end(), INT_MIN);
        omitted = entries = 0;
    }
    template <int K> Light read(int c, int j) const {
        if constexpr (K == 3)
            return local[c][j];
        else {
            int i = list[c][j];
            if constexpr (K == 0 || K == 4)
                return entities[i].l;
            if constexpr (K == 1)
                return hot[i];
            return {xs[i], ys[i], zs[i], parts[i]};
        }
    }
    template <int K> void frame(int t) {
        for (int c = 0; c < C; c++) {
            if constexpr (K == 3)
                local[c].clear();
            else
                list[c].clear();
        }
        for (int i = 0; i < n; i++) {
            if (absent(i, t)) {
                omitted++;
                continue;
            }
            auto v = at(i, t);
            if constexpr (K == 0 || K == 4)
                entities[i].l = v;
            else if constexpr (K == 1)
                hot[i] = v;
            else if constexpr (K == 2 || K == 5) {
                xs[i] = v.x;
                ys[i] = v.y;
                zs[i] = v.z;
                parts[i] = v.data;
            }
            int r = v.data & 255;
            for (int z = max(0, v.z - r) / 32; z <= min(127, v.z + r) / 32; z++)
                for (int y = max(0, v.y - r) / 32; y <= min(255, v.y + r) / 32; y++)
                    for (int x = max(0, v.x - r) / 32; x <= min(255, v.x + r) / 32; x++) {
                        int c = (z * 8 + y) * 8 + x;
                        entries++;
                        if constexpr (K == 3)
                            local[c].push_back(v);
                        else
                            list[c].push_back(i);
                    }
        }
        for (int c = 0; c < C; c++) {
            int size = K == 3 ? int(local[c].size()) : int(list[c].size());
            auto dest = &image[(t * C + c) * 24];
            if constexpr (K < 4) {
                for (int p = 0; p < 8; p++) {
                    int red = 0, green = 0, blue = 0;
                    int x = pos(c, p, 0), y = pos(c, p, 1), z = pos(c, p, 2);
                    for (int j = 0; j < size; j++) {
                        Light v = read<K>(c, j);
                        int a = v.x - x, b = v.y - y, d = v.z - z, r = v.data & 255;
                        int w = max(0, r * r - a * a - b * b - d * d);
                        red += w * int((v.data >> 8) & 255);
                        green += w * int((v.data >> 16) & 255);
                        blue += w * int(v.data >> 24);
                    }
                    dest[p] = red;
                    dest[p + 8] = green;
                    dest[p + 16] = blue;
                }
            } else {
                auto broadcast = [](int v) { return _mm256_set1_epi32(v); };
                __m256i coords[3], rgb[3]{};
                for (int a = 0; a < 3; a++) {
                    int row[8];
                    for (int p = 0; p < 8; p++)
                        row[p] = pos(c, p, a);
                    coords[a] = _mm256_loadu_si256((__m256i *)row);
                }
                for (int j = 0; j < size; j++) {
                    auto v = read<K>(c, j);
                    int r = v.data & 255;
                    auto w = broadcast(r * r);
                    int data[3] = {v.x, v.y, v.z};
                    for (int a = 0; a < 3; a++) {
                        auto diff = _mm256_sub_epi32(coords[a], broadcast(data[a]));
                        w = _mm256_sub_epi32(w, _mm256_mullo_epi32(diff, diff));
                    }
                    w = _mm256_max_epi32(w, broadcast(0));
                    for (int a = 0; a < 3; a++)
                        rgb[a] = _mm256_add_epi32(
                            rgb[a],
                            _mm256_mullo_epi32(w, broadcast((v.data >> (8 * a + 8)) & 255)));
                }
                for (int a = 0; a < 3; a++)
                    _mm256_storeu_si256((__m256i *)(dest + a * 8), rgb[a]);
            }
        }
    }
    void run(int m) {
        for (int t = 0; t < F; t++)
            switch (m) {
            case 0:
                frame<0>(t);
                break;
            case 1:
                frame<1>(t);
                break;
            case 2:
                frame<2>(t);
                break;
            case 3:
                frame<3>(t);
                break;
            case 4:
                frame<4>(t);
                break;
            case 5:
                frame<5>(t);
                break;
            }
    }
    void details() const { cout << "," << entries << "," << omitted; }
    pair<size_t, double> verify() const {
        insist(image == ref, "light mismatch");
        return {image.size(), 0};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"tiny", "standard", "repeat", "large", "many", "missing"},
                                {"records", "hot", "columns", "copies", "avx", "avxCols"});
}
