#include "../shadow-reuse/device.hpp"
#include <cmath>
#include <numeric>

const vector<string> cases{"train", "fresh", "edges", "single"};
const vector<string> methods{"direct", "hand", "v2", "v3",  "v4",  "v5",  "v6",
                             "v7",     "v8",   "v9", "v10", "v11", "v12", "v13"};

double reference(double start, double s, U count) {
    double u = start;
    for (U j = 0; j < count; j++) {
        // de Casteljau on [0,s,s,1]
        double a = u * s, b = s + (1 - s) * u;
        double c = a + (s - a) * u, d = s + (b - s) * u;
        u = 0.75 * start + 0.25 * (c + (d - c) * u);
    }
    return u;
}
int main(int argc, char **argv) try {
    string cmd = argv[1];
    bool check = cmd == "check", stats = cmd == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, methods, 1, stats);
    if (stats)
        return 0;
    cout << setprecision(12)
         << (check ? "case,method,items,max_error\n" : "case,round,method,us\n");
    mt19937 rng(1991 + (check ? 0 : stoul(argv[2])));
    auto jobs = methods, scenes = cases;
    shuffle(scenes.begin(), scenes.end(), rng);
    for (auto s : scenes) {
        U count = s == "single" ? 1 : 32;
        mt19937 input(s == "train" ? 31 : 8849);
        vector<U> packed(N);
        vector<double> ref(N);
        U edge[] = {0, 1, 2, 16383, 16384, 16385, 32766, 32767, 32768};
        for (U j = 0; j < N; j++) {
            U a = input() % 32769, b = input() % 32769;
            if (s == "edges") {
                a = edge[j % 9];
                b = edge[(j / 9) % 9];
            }
            packed[j] = a | (b << 16);
            ref[j] = reference(a / 32768., b / 32768., count);
        }
        g.start();
        g.upload(0, 0, packed.data(), N);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (auto &m : jobs) {
                g.start();
                g.bind(0, count + 1);
                g.beginTime();
                g.dispatch(m);
                g.endTime();
                g.readback(3, g.bytes);
                g.submit();
                auto us = g.elapsed();
                double worst = 0;
                for (U j = 0; j < N; j++) {
                    double diff = abs(((float *)g.ptr)[j] - ref[j]);
                    test(diff <= 1.e-6, "curve error");
                    worst = max(worst, diff);
                }
                if (check)
                    cout << s << "," << m << "," << N << "," << worst << "\n";
                else if (r >= 0)
                    cout << s << "," << r << "," << m << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
