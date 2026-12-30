#define EXTRA_FIELDS ",vertices,skipped,tie_errors"
#include "../cpu.hpp"

constexpr int W = 256, K = 512, L = K * 32;
struct Point {
    int x, y;
};
struct Experiment {
    vector<Point> patch = vector<Point>(K);
    vector<int> z = vector<int>(L), order = vector<int>(L), sorted = vector<int>(L);
    vector<U> initial = vector<U>(W * W), ref, image = vector<U>(W * W);
    array<int, K> nearZ{};
    int top[32 * 32]{}, tags[32];
    Point cache[32];
    bool tie;
    static U key(int depth, int id) { return (U(depth) << 16) | U(id); }
    explicit Experiment(string s) : tie(s == "ties") {
        mt19937 rng(s == "repeat" ? 93121 : 15535);
        for (int i = 0; i < W * W; i++) {
            int x = i % W, y = i / W;
            int v = s == "open"    ? 1023
                    : s == "wall"  ? 100
                    : s == "holes" ? ((x % 8 == 3 && y % 8 == 3) ? 1023 : 100)
                    : s == "ties"  ? 250
                                   : (x < 172 && y > 22 ? 100 : 1023);
            initial[i] = key(v, 65535);
        }
        iota(order.begin(), order.end(), 0);
        if (s != "ordered")
            shuffle(order.begin(), order.end(), rng);
        for (int p = 0; p < K; p++) {
            patch[p] = {int(rng() % 241), int(rng() % 241)};
            int h = tie ? 250 : 150 + int(rng() % 600);
            nearZ[p] = 1024;
            for (int i = p * 32; i < p * 32 + 32; i++) {
                z[i] = tie ? h : h + int(rng() % 65);
                nearZ[p] = min(nearZ[p], z[i]);
            }
        }
        // Direct cell-local triangle selection. On the diagonal both IDs
        // participate, with lexicographic depth and original ID ties.
        ref = initial;
        for (int p = 0; p < K; p++)
            for (int v = 0; v < 16; v++)
                for (int u = 0; u < 16; u++) {
                    U &pixel = ref[(patch[p].y + v) * W + patch[p].x + u];
                    int i = 32 * p + 2 * ((v / 4) * 4 + u / 4);
                    if (v % 4 <= u % 4)
                        pixel = min(pixel, key(z[i], i));
                    if (v % 4 >= u % 4)
                        pixel = min(pixel, key(z[i + 1], i + 1));
                }
    }
    Point transform(int p, int j) {
        int id = p * 25 + j, k = id % 32;
        if (tags[k] != id) {
            transforms++;
            tags[k] = id;
            cache[k] = {patch[p].x + (j % 5) * 4, patch[p].y + (j / 5) * 4};
        }
        return cache[k];
    }
    static int edge(Point a, Point b, int x, int y) {
        return (b.x - a.x) * (2 * y + 1 - 2 * a.y) - (b.y - a.y) * (2 * x + 1 - 2 * a.x);
    }
    void draw(int id) {
        int cell = (id % 32) / 2, p = id / 32;
        int j = (cell / 4) * 5 + cell % 4;
        auto a = transform(p, j), b = transform(p, j + (id % 2 ? 6 : 1)),
             c = transform(p, j + (id % 2 ? 5 : 6));
        U value = key(z[id], id);
        for (int y = a.y; y < a.y + 4; y++)
            for (int x = a.x; x < a.x + 4; x++)
                if (edge(a, b, x, y) >= 0 && edge(b, c, x, y) >= 0 && edge(c, a, x, y) >= 0)
                    image[y * W + x] = min(image[y * W + x], value);
    }
    void reset() {
        fill_n(tags, 32, -1);
        transforms = skips = 0;
    }
    int transforms = 0, skips = 0;
    void run(int m) {
        image = initial;
        if (m == 0) {
            for (int i : order)
                draw(i);
            return;
        }
        if (m == 1 || m == 3) {
            int next[K];
            for (int i = 0; i < K; i++)
                next[i] = 32 * i;
            for (int i : order)
                sorted[next[i / 32]++] = i;
        }
        if (m >= 3) {
            for (int by = 0; by < 32; by++)
                for (int bx = 0; bx < 32; bx++) {
                    U bound = 0;
                    for (int y = 8 * by; y < 8 * by + 8; y++)
                        for (int x = 8 * bx; x < 8 * bx + 8; x++)
                            bound = max(bound, initial[y * W + x]);
                    top[by * 32 + bx] = int(bound >> 16);
                }
        }
        for (int p = 0; p < K; p++) {
            if (m >= 3) {
                int farZ = 0;
                for (int y = patch[p].y / 8; y <= (patch[p].y + 15) / 8; y++)
                    for (int x = patch[p].x / 8; x <= (patch[p].x + 15) / 8; x++)
                        farZ = max(farZ, top[y * 32 + x]);
                if (nearZ[p] > farZ) {
                    skips++;
                    continue;
                }
            }
            for (int j = 32 * p; j < 32 * p + 32; j++)
                draw((m == 1 || m == 3) ? sorted[j] : j);
        }
    }
    int changes() const {
        return int(
            inner_product(ref.begin(), ref.end(), initial.begin(), 0, plus<>(), not_equal_to<>()));
    }
    void details() const {
        cout << "," << transforms << "," << skips << "," << (tie ? changes() : 0);
    }
    pair<int, double> verify() const {
        insist(image == ref, "coverage or tie");
        if (tie)
            insist(!skips && changes() > 0, "equality must retain winners");
        return {W * W, 0};
    }
};
int main(int argc, char **argv) {
    return runSuite<Experiment>(argc, argv,
                                {"open", "wall", "partial", "repeat", "holes", "ties", "ordered"},
                                {"raw", "group", "resident", "built", "culled"});
}
