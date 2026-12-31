// Reuse study 78's exact fixtures, level builders and bitwise range verifier.
// Give its standalone entry point a different name within this translation unit.
#define main continuous78main
#include "../continuous-shadows/study.cpp"
#undef main
#include <cstring>

const vector<string> cases80 = {"contact", "medium", "broad", "large",  "rough",
                                "edges",   "wall",   "cut",   "strips", "shuffle"};
#ifdef CONTROLS
const vector<string> tests80 = {"full", "sector", "loops", "four"};
#else
const vector<string> tests80 = {"full",   "cached",      "square",     "sector",
                                "hybrid", "squareBuild", "sectorBuild"};
#endif

Fixture input80(string s) {
    if (s == "shuffle") {
        Fixture f("broad");
        mt19937 rng(80123);
        shuffle(f.queries.begin(), f.queries.end(), rng);
        return f;
    }
    if (s != "wall" && s != "cut" && s != "strips")
        return Fixture(s);
    Fixture f("broad");
    double A = double(farZ) / (farZ - nearZ);
    for (int y = 0; y < f.side; ++y)
        for (int x = 0; x < f.side; ++x) {
            bool dark = s == "wall" || (s == "cut" ? x % f.tile < 525 : (x + 5) % 128 < 78);
            f.depth[y * Atlas::width + x] = float(A - A * nearZ / (dark ? 2.0 : 11.0));
        }
    if (s == "cut")
        for (auto &q : f.queries) {
            U x = q.xy & 65535u;
            q.xy = (q.xy & 0xffff0000u) | (x / 1024 * 1024 + 484 + (x % 1024) / 12);
        }
    return f;
}

double measure80(Atlas &a, string method, U count, int side, bool check) {
    bool build = method == "hybrid" || method == "squareBuild" || method == "sectorBuild";
    if (method == "cached")
        method = "hybrid";
    if (method == "squareBuild")
        method = "square";
    if (method == "sectorBuild")
        method = "sector";
    a.start();
    if (check) {
        vkCmdFillBuffer(a.cb, a.bufs[3].id, 0, VK_WHOLE_SIZE, 0xffffffff);
        a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    a.bindAll();
    a.beginTime();
    if (build)
        levels(a, side);
    a.runShader(method, count);
    a.endTime();
    a.readback(3, 4 * count);
    a.submit();
    return a.elapsed();
}

vector<float> read80(Atlas &a, string m, U n, int side) {
    measure80(a, m, n, side, true);
    auto v = static_cast<const float *>(a.ptr);
    return {v, v + n};
}

void verify80(Atlas &a, Fixture &f, const string &scene, U batches) {
    U n = N * batches;
    auto get = [&](string m) { return read80(a, m, n, f.side); };
    auto ref = get("full"), width = get("width"), audit = get("audit"), sq = get("auditSquare");
    U wide = 0, partial = 0, all = 0, some = 0, lit = 0, shadow = 0, square = 0, extra = 0;
    for (U j = 0; j < n; j++) {
        test(isfinite(ref[j]) && ref[j] >= 0 && ref[j] <= 1, "reference");
        test(width[j] >= 1 && width[j] <= 102.401f, "width");
        test(audit[j] >= 0 && audit[j] < 256 && audit[j] == floor(audit[j]), "sector proof failed");
        test(sq[j] >= 0 && sq[j] <= 2 && sq[j] == floor(sq[j]), "square proof failed");
        if (width[j] <= 8) {
            test(audit[j] == 0 && sq[j] == 0, "wrong width");
            continue;
        }
        wide++;
        partial += ref[j] > 0 && ref[j] < 1;
        square += sq[j] != 0;
        U groups = 0;
        for (U k = 0; k < 4; ++k) {
            U tag = (U(audit[j]) >> (2 * k)) & 3;
            test(tag < 3, "invalid audit");
            lit += tag == 1;
            shadow += tag == 2;
            groups += tag != 0;
        }
        all += groups == 4;
        some += groups > 0 && groups < 4;
        extra += groups > 0 && sq[j] == 0;
    }
    auto list = tests80;
    list.push_back("unsafe");
    for (auto &m : list) {
        auto result = get(m);
        U wrong = 0;
        float peak = 0;
        for (U j = 0; j < n; j++) {
            test(0 <= result[j] && result[j] <= 1, "visibility");
            wrong += memcmp(&ref[j], &result[j], 4) != 0;
            peak = max(peak, abs(ref[j] - result[j]));
        }
        cout << scene << batches << ',' << m << ',' << n << ',' << wide << ',' << partial << ','
             << square << ',' << all << ',' << some << ',' << extra << ',' << lit << ',' << shadow
             << ',' << wrong << ',' << peak << endl;
        test(m == "unsafe" || wrong == 0, "incorrect result");
    }
}
int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run SEED");
    string task = argv[1];
    bool check = task == "check", stats = task == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a({"reduce32", "reduce128", "full", "hybrid", "width", "square", "sector", "unsafe", "audit",
             "auditSquare"
#ifdef CONTROLS
             ,
             "loops", "four"
#endif
            },
            stats);
    if (stats)
        return 0;
    test(check || (task == "run" && argc == 3), "command");
    cout << setprecision(12);
    cout << (check ? "case,method,count,wide,partial,square,all,some,extra,lit,dark,wrong,peak\n"
                   : "case,round,method,us\n");
    mt19937 gen(check ? 0 : 8029 + stoul(argv[2]));
    auto order = cases80;
    if (!check)
        shuffle(order.begin(), order.end(), gen);
    for (auto &scene : order) {
        Fixture f = input80(scene);
        f.stage(a);
        prepareCache(a, f.side);
        if (check) {
            verifyLevels(a, f);
            for (U b : {1, 8})
                verify80(a, f, scene, b);
            continue;
        }
        map<U, vector<float>> refs;
        vector<pair<string, U>> jobs;
        for (U b : {1, 8}) {
            refs[b] = read80(a, "full", N * b, f.side);
            for (auto &m : tests80)
                jobs.emplace_back(m, b);
        }
        for (int r = -2; r < 5; ++r) {
            shuffle(jobs.begin(), jobs.end(), gen);
            for (auto &job : jobs) {
                auto [m, b] = job;
                double us = measure80(a, m, N * b, f.side, false);
                test(memcmp(refs[b].data(), a.ptr, 4 * N * b) == 0, "timed result changed");
                if (r >= 0)
                    cout << scene << b << ',' << r << ',' << m << ',' << us << '\n';
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
