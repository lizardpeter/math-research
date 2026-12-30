#include "../shadow-reuse/device.hpp"
#include <cmath>

constexpr U K = 8 * N;
static_assert(N == 131072);
const vector<string> methods = {"phase", "four", "sample", "box2",    "box4",
                                "both",  "ends", "wave",   "project", "together"};
const vector<string> labels = {"far",   "middle", "near",   "cross",
                               "mixed", "sorted", "limits", "slant"};
struct Pt {
    float x, y, z, w;
};

vector<Pt> generate(int sc) {
    bool sorted = sc == 5;
    if (sorted)
        sc = 4;
    mt19937 gen(1699 + sc);
    auto at = [&](int base, int span) { return (base + int(gen() % U(span))) / 128.0f; };
    vector<Pt> a(2 * N);
    for (U i = 0; i < N; i++) {
        int type = sc == 4 ? (i % 4 == 0 ? 2 : 0) : sc;
        Pt p{}, q{};
        auto cell = [&](int h, int range) {
            return Pt{at(-384, 769), at(-384, 769), at(h, range), 0};
        };
        if (type == 0) {
            p = cell(1600, 512);
            q = cell(1600, 512);
        }
        if (type == 1) {
            p = cell(960, 256);
            q = cell(960, 256);
        }
        if (type == 2) {
            p = cell(64, 256);
            q = cell(64, 256);
        }
        if (type == 3) {
            p = {at(-2048, 512), at(-64, 129), at(64, 128), 0};
            q = {at(1536, 512), at(-64, 129), at(64, 128), 0};
        }
        if (type == 6) {
            int h = (i % 2) ? 1500 : 923;
            p = {at(-16, 33), at(-16, 33), at(h - 3, 7), 0};
            q = {at(-16, 33), at(-16, 33), at(h - 3, 7), 0};
        }
        if (type == 7) {
            p = {at(2304, 128), 0, at(64, 160), 0};
            q = {0, at(2304, 128), at(64, 160), 0};
        }
        U j = sorted ? (i % 4) * (N / 4) + i / 4 : i;
        a[j] = p;
        a[j + N] = q;
    }
    return a;
}

double closestCoord(double p, double q) { return max(0., max(min(p, q), -max(p, q))); }

struct Reference {
    vector<double> target;
    U second = 0, fourth = 0;
    Reference(const vector<Pt> &rays) : target(K) {
        for (U i = 0; i < N; i++) {
            Pt p = rays[i], q = rays[i + N];
            double dx = closestCoord(p.x, q.x), dy = closestCoord(p.y, q.y),
                   dz = closestCoord(p.z, q.z);
            double f = dx * dx + dy * dy + dz * dz;
            second += f >= 137.3125;
            fourth += f >= 52;
            for (int k = 0; k < 8; ++k) {
                double t = (k + .5) / 8;
                double x = p.x + (q.x - p.x) * t, y = p.y + (q.y - p.y) * t,
                       z = p.z + (q.z - p.z) * t;
                test(x * x + y * y + z * z >= f && z >= .5, "interval enclosure");
                auto corner = [&](double a, double b) {
                    return atan2(a * b, z * sqrt(a * a + b * b + z * z));
                };
                double angle = corner(x + .75, y + .5) - corner(x - .75, y + .5) -
                               corner(x + .75, y - .5) + corner(x - .75, y - .5);
                test(angle > 0 && angle < 3.141593, "branch");
                target[k * N + i] = angle;
            }
        }
    }
    void check(int sc, string m, const float *data) const {
        double peak = 0, total = 0;
        U bad = 0;
        for (U k = 0; k < K; k++) {
            test(isfinite(data[k]), "nonfinite result");
            double e = abs(target[k] - data[k]);
            peak = max(peak, e);
            total += e;
            bad += e > 1e-5;
        }
        cout << labels[sc] << "," << m << "," << K << "," << second << "," << fourth << "," << peak
             << "," << total / K << "," << bad << "\n";
        test(!bad || m == "ends", "absolute tolerance");
    }
};

int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run <seed>");
    string action = argv[1];
    bool check = action == "check", stats = action == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    constexpr VkDeviceSize bytes = 4 * K;
    static_assert(bytes == sizeof(Pt) * 2 * N);
    Device g(1, methods, 1, stats, {}, false, {bytes, 16, 16, bytes, bytes, 16});
    if (stats)
        return 0;
    test(check || (argc == 3 && action == "run"), "arguments");
    cout << setprecision(12);
    if (check)
        cout << "case,method,count,box2,box4,peak,mean,bad\n";
    else
        cout << "case,round,method,us\n";
    mt19937 gen(check ? 0 : 1138 + stoul(argv[2]));
    vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7};
    if (!check)
        shuffle(order.begin(), order.end(), gen);
    for (int sc : order) {
        auto input = generate(sc);
        g.start();
        g.upload(0, 0, input.data(), K);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
        auto issue = [&](string m, bool heat) {
            if (heat) {
                g.start();
                g.bind();
                for (int w = 0; w < 12; w++) {
                    g.dispatch("phase");
                    g.sync();
                }
                g.submit();
            }
            g.start();
            g.bind();
            g.beginTime();
            g.dispatch(m);
            g.endTime();
            g.readback(3, bytes);
            g.submit();
            return g.elapsed();
        };
        auto jobs = methods;
        if (check) {
            Reference exact(input);
            for (auto m : jobs) {
                issue(m, false);
                exact.check(sc, m, (float *)g.ptr);
            }
        } else {
            map<string, vector<float>> cached;
            for (auto m : jobs) {
                issue(m, false);
                float *v = (float *)g.ptr;
                cached[m].assign(v, v + K);
            }
            for (int r = -2; r < 5; r++) {
                shuffle(jobs.begin(), jobs.end(), gen);
                for (auto m : jobs) {
                    double us = issue(m, true);
                    test(memcmp(cached[m].data(), g.ptr, bytes) == 0, "unstable GPU results");
                    if (r >= 0)
                        cout << labels[sc] << "," << r << "," << m << "," << us << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
