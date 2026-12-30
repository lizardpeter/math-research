#include "../depth-textures/atlas.hpp"
#include <cmath>

// Four square shadow maps in the active part of a D32 atlas.
constexpr float nearZ = 0.125f, farZ = 48.f;
const vector<string> scenes = {"contact", "thin",      "bands", "medium", "broad", "rough",
                               "edges",   "threshold", "small", "mixed",  "large"};
const vector<string> methods = {"full", "pin", "hybrid", "cached", "local", "force"};
struct Input {
    U xy;
    float z;
    U params;
    float radius;
};
static_assert(sizeof(Input) == 16);

struct Fixture {
    string name;
    int tile, side;
    float source;
    vector<float> depth;
    vector<Input> queries;
    Fixture(string s)
        : name(s), tile(s == "small"   ? 256
                        : s == "mixed" ? 512
                                       : 1024),
          side(tile * 2), depth(Atlas::pixels, 1.f), queries(Atlas::total) {
        double k = s == "large"       ? 24
                   : s == "broad"     ? 8
                   : s == "medium"    ? 5
                   : s == "mixed"     ? 6
                   : s == "threshold" ? 4
                                      : 3.5;
        source = float(16 * k / tile);
        mt19937 gen(14229);
        auto rand01 = [&]() { return (gen() >> 8) / 16777216.; };
        for (int y = 0; y < side; y++)
            for (int x = 0; x < side; x++) {
                double surface = 8 + .22 * sin(x * .022) * cos(y * .034);
                int strip = ((x + int(16 * sin(y * .011))) / 128 + y / 256) & 1;
                double d = surface;
                if (s == "thin")
                    d = (x % 13 == 1 || (x + 2 * y) % 61 == 0) ? 7.5 : 9.25;
                if (s == "bands")
                    d = ((x / 256 + y / 256) & 1) ? 3.5 : 12;
                if (s == "medium")
                    d = ((x + 2 * y) / 18) & 1 ? 4.25 : 9.5;
                if (s == "broad" || s == "large")
                    d = strip ? 1.45 : 9.5;
                if (s == "rough")
                    d = .65 + rand01() * 12;
                if (s == "edges")
                    d = (x / tile + 2 * (y / tile)) % 2 == 0 ? ((x % 9 == 0) ? 3 : 9.2)
                                                             : ((y % 7 == 0) ? 10 : 4);
                if (s == "threshold")
                    d = (x % 9 <= 3) ? 6.4 + ((y / 64) % 5 - 2) * .0003 : 9.0;
                if (s == "mixed")
                    d = strip ? (x % 10 < 4 ? 2.8 : 9.4) : surface;
                double A = double(farZ) / (farZ - nearZ);
                depth[Atlas::width * y + x] = float(A - A * nearZ / d);
            }
        for (U i = 0; i < Atlas::total; i++) {
            int x = int(2 * (i % 1024) + 1) * tile / 1024;
            int y = int(16 * ((i % N) / 1024) + 2 * (i / N)) * tile / 1024;
            if (s == "edges") {
                int p = int(i % 5) + 1;
                if (i & 8)
                    x = (x / tile) * tile + ((i & 16) ? p : tile - 1 - p);
                else
                    y = (y / tile) * tile + ((i & 16) ? p : tile - 1 - p);
            }
            int span = s == "edges" ? 112 : 26;
            int a = int(gen() % (2 * span + 1)) - span, b = int(gen() % (2 * span + 1)) - span;
            double z = 8.;
            if (s == "contact" || s == "small" || s == "mixed")
                z += .22 * sin(x * .022) * cos(y * .034) + .18 * (rand01() - .35);
            if (s == "threshold")
                z += .00004 * (int(i % 11) - 5);
            if (s == "rough")
                z += 2 * rand01() - 1;
            queries[i] = {U(x) | (U(y) << 16), float(z),
                          U(a & 255) | (U(b & 255) << 8) | (U(tile) << 16), source};
        }
    }
    void stage(Atlas &a) { a.stage(depth, queries.data()); }
};

void levels(Atlas &a, int side) {
    for (auto m : {"reduce32", "reduce128"}) {
        U size = side / (string(m) == "reduce32" ? 32 : 512);
        vkCmdBindPipeline(a.cb, VK_PIPELINE_BIND_POINT_COMPUTE, a.pipelines.at(m));
        vkCmdDispatch(a.cb, size, size, 1);
        a.sync();
    }
}

bool usesLevels(string m) { return m == "pin" || m == "hybrid" || m == "local" || m == "actions"; }
void prepareCache(Atlas &a, int side) {
    a.start();
    a.bindAll();
    levels(a, side);
    a.submit();
}

double issue(Atlas &a, string m, U n, int side, bool check) {
    a.start();
    if (check) {
        vkCmdFillBuffer(a.cb, a.bufs[3].id, 0, VK_WHOLE_SIZE, 0xffffffff);
        a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    a.bindAll();
    a.beginTime();
    if (usesLevels(m))
        levels(a, side);
    a.runShader(m == "cached" ? "hybrid" : m, n);
    a.endTime();
    a.readback(3, 4 * n);
    a.submit();
    return a.elapsed();
}

void verifyLevels(Atlas &a, const Fixture &s) {
    for (U b : {32, 128}) {
        a.start();
        a.bindAll();
        levels(a, s.side);
        U stride = Atlas::width / b;
        a.readback(b == 32 ? 1 : 2, 8 * stride * stride);
        a.submit();
        auto v = static_cast<const float *>(a.ptr);
        for (int y = 0; y < s.side; y += b)
            for (int x = 0; x < s.side; x += b) {
                float low = 1, high = 0;
                for (U i = 0; i < b; i++)
                    for (U j = 0; j < b; j++) {
                        float d = s.depth[(y + i) * Atlas::width + x + j];
                        low = min(low, d);
                        high = max(high, d);
                    }
                int index = (y / b) * stride + x / b;
                test(v[2 * index] == low && v[2 * index + 1] == high, "incorrect depth range");
            }
    }
}

void verify(Atlas &a, const Fixture &f) {
    verifyLevels(a, f);
    for (U b : {1, 8}) {
        U n = N * b;
        auto collect = [&](string m) {
            issue(a, m, n, f.side, true);
            auto p = static_cast<const float *>(a.ptr);
            return vector<float>(p, p + n);
        };
        auto action = collect("actions"), width = collect("width");
        U five = 0, sixteen = 0, thirtytwo = 0, pinned = 0, lit = 0, shadow = 0, both = 0,
          partial = 0;
        vector<float> ref = collect("full");
        for (U i = 0; i < n; i++) {
            float w = width[i], r = ref[i], x = action[i];
            test(w >= 1 && w <= .1f * f.tile + .001f, "invalid radius");
            test(r >= 0 && r <= 1, "invalid reference");
            test(x >= 0 && x <= 5 && x == floor(x), "invalid route");
            five += w <= 2;
            sixteen += w > 2 && w <= 8;
            thirtytwo += w > 8;
            partial += r > 0 && r < 1;
            U tag = U(x);
            if (tag & 1) {
                pinned++;
                test(w == 1, "incorrect floor proof");
            }
            if (tag & 2) {
                lit++;
                test(r == 1, "incorrect light proof");
            }
            if (tag & 4) {
                shadow++;
                test(r == 0, "incorrect dark proof");
            }
            both += (tag & 1) && (tag & 6);
        }
        for (auto m : methods) {
            auto out = collect(m);
            U wrong = 0;
            double peak = 0, total = 0;
            for (U i = 0; i < n; i++) {
                test(out[i] >= 0 && out[i] <= 1, "bad visibility");
                double e = abs(double(out[i]) - ref[i]);
                wrong += memcmp(&out[i], &ref[i], sizeof(float)) != 0;
                peak = max(peak, e);
                total += e;
            }
            if (wrong && m != "local" && m != "force")
                cerr << f.name << b << " " << m << " wrong " << wrong << " peak " << peak << "\n";
            cout << f.name << b << "," << m << "," << n << "," << f.tile << "," << five << ","
                 << sixteen << "," << thirtytwo << "," << pinned << "," << lit << "," << shadow
                 << "," << both << "," << partial << "," << wrong << "," << peak << "," << total / n
                 << "\n";
        }
    }
}
#ifdef DECIDE
#include "decide.hpp"
#elif defined(REFRESH)
#include "refresh.hpp"
#else
int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run <seed>");
    string action = argv[1];
    bool check = action == "check", stats = action == "stats";
    vector<string> kernels = {"reduce32", "reduce128", "full",    "pin",  "hybrid",
                              "local",    "force",     "actions", "width"};
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a(kernels, stats);
    if (stats)
        return 0;
    test(check || (action == "run" && argc == 3), "command");
    cout << setprecision(12);
    cout << (check ? "case,method,count,tile,five,sixteen,thirtytwo,pinned,lit,shadow,both,partial,"
                     "wrong,peak,mae\n"
                   : "case,round,method,us\n");
    mt19937 rng(check ? 0 : 1823 + stoul(argv[2]));
    auto order = scenes;
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    for (auto scene : order) {
        Fixture f(scene);
        f.stage(a);
        prepareCache(a, f.side);
        if (check) {
            verify(a, f);
            continue;
        }
        using Job = pair<string, U>;
        vector<Job> jobs;
        map<Job, vector<float>> cached;
        for (U b : {1, 8})
            for (auto m : methods) {
                jobs.emplace_back(m, b);
                issue(a, m, N * b, f.side, false);
                auto v = static_cast<const float *>(a.ptr);
                cached[jobs.back()].assign(v, v + N * b);
            }
        for (int r = -2; r < 5; r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (auto job : jobs) {
                auto [m, b] = job;
                double us = issue(a, m, N * b, f.side, false);
                test(memcmp(cached.at(job).data(), a.ptr, 4 * N * b) == 0, "unstable GPU result");
                if (r >= 0)
                    cout << scene << b << "," << r << "," << m << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
#endif
