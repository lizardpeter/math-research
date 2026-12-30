#include "../depth-textures/field.hpp"

const vector<string> scenes{"open", "shuffle", "contact", "bands", "thin",
                            "wide", "steps",   "rough",   "seam"};
const vector<string> methods{"full", "wide", "tight", "late", "empty", "near", "pinned", "hybrid"};

void layers(Field &f) {
    bool thin = f.scene == "thin", wide = f.scene == "wide";
    if (!(thin || wide || f.scene == "bands"))
        return;
    for (int y = 0; y < Field::W; y++)
        for (int x = 0; x < Field::W; x++) {
            bool front = thin ? (x % 8 == 1 && y % 8 == 0) : ((x / 64 + y / 64) & 1) != 0;
            f.depth[y * Field::W + x] = front ? (wide ? 8000 : 28000) : (wide ? 52000 : 36000);
        }
    for (auto &q : f.inputs) {
        int bias = max(abs(int(int16_t(q.x >> 16))), abs(int(int16_t(q.y >> 16))));
        q.raw = 32000 + bias;
    }
}

struct Answer {
    int value;
    bool broad, tight, fixed, missed;
    int radius;
};

Answer solve(const Field &f, Query q) {
    int x = q.cx(), y = q.cy(), z = q.z();
    auto X = [&](int i) { return clamp(i, x & ~1023, x | 1023); };
    auto Y = [&](int j) { return clamp(j, y & ~1023, y | 1023); };
    long long sum = 0, count = 0;
    for (int dy : {-7, -2, 2, 7})
        for (int dx : {-7, -2, 2, 7}) {
            int d = f.get(X(x + dx), Y(y + dy));
            if (d < z) {
                sum += d;
                count++;
            }
        }
    // Independent cutoff via integer inequalities, no division or reciprocal.
    auto radius = [&](long long s, long long n) {
        int r = 1;
        while (n && r < 7 && 4 * (z * n - s) >= r * max(s, n * 1024))
            ++r;
        return r;
    };
    int r = radius(sum, count), value = 0;
    for (int j : {-16, -5, 5, 16})
        for (int i : {-16, -5, 5, 16}) {
            int u = 16 * x + int(q.phase & 15) + i * r, v = 16 * y + int(q.phase >> 4) + j * r;
            int l = int(floor(u / 16.)), t = int(floor(v / 16.)), a = u - 16 * l, b = v - 16 * t;
            for (int h = 0; h < 2; h++)
                for (int w = 0; w < 2; w++)
                    if (f.get(X(l + w), Y(t + h)) >= z)
                        value += (w ? a : 16 - a) * (h ? b : 16 - b);
        }
    auto bounds = [&](int left, int top, int right, int bottom) {
        Range box;
        for (int j = Y(top) >> 3; j <= (Y(bottom) >> 3); ++j)
            for (int i = X(left) >> 3; i <= (X(right) >> 3); ++i) {
                Range b = f.tile[j * 256 + i];
                box.add(b.low);
                box.add(b.high);
            }
        return box;
    };
    Range big = bounds(x - 8, y - 8, x + 8, y + 8);
    auto early = [&](Range b) {
        int proof = b.proof(z);
        test(proof == 2 || value == 4096 * proof, "invalid certificate");
        return proof != 2;
    };
    bool broad = early(big);
    int cap = big.low >= z ? 1 : radius(big.low, 1);
    test(r <= cap, "radius bound");
    bool tight = !broad && cap <= 3 && early(bounds(x - cap, y - cap, x + cap + 1, y + cap + 1));
    return {value, broad, tight, !broad && cap == 1, count == 0 && value != 4096, r};
}

void clear(Atlas &a, U slot) {
    vkCmdFillBuffer(a.cb, a.bufs[slot].id, 0, VK_WHOLE_SIZE, 0xffffffff);
    a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

double issue(Atlas &a, string m, U count, bool check) {
    a.start();
    if (check) {
        clear(a, 1);
        clear(a, 2);
        clear(a, 3);
    }
    a.bindAll();
    a.beginTime();
    if (m != "full" && m != "empty") {
        a.runShader("build", Atlas::tiles);
        a.sync();
        if (m != "late") {
            a.runShader("grow", Atlas::tiles);
            a.sync();
        }
    }
    a.runShader(m, count);
    a.endTime();
    a.readback(3, 4 * count);
    a.submit();
    return a.elapsed();
}

void verify(Atlas &a, const Field &f) {
    vector<Answer> ref;
    ref.reserve(Atlas::total);
    for (auto q : f.inputs)
        ref.push_back(solve(f, q));
    for (U b : {1, 8}) {
        U n = N * b, broad = 0, tight = 0, fixed = 0, r7 = 0, mixed = 0, missed = 0;
        for (U i = 0; i < n; i++) {
            auto c = ref[i];
            broad += c.broad;
            tight += c.tight;
            fixed += c.fixed;
            r7 += c.radius == 7;
            mixed += c.value > 0 && c.value < 4096;
            missed += c.missed;
        }
        for (auto m : methods) {
            issue(a, m, n, true);
            auto v = static_cast<const float *>(a.ptr);
            U wrong = 0;
            int peak = 0;
            for (U i = 0; i < n; i++) {
                float x = v[i];
                test(isfinite(x) && x >= 0 && x <= 4096 && floor(x) == x, "invalid response");
                auto c = ref[i];
                test(x == ((m == "empty" && c.missed) ? 4096 : c.value), "filter mismatch");
                wrong += x != c.value;
                peak = max(peak, abs(int(x) - c.value));
            }
            test(wrong == (m == "empty" ? missed : 0), "error count");
            cout << f.scene << b << "," << m << "," << n << "," << broad << "," << tight << ","
                 << fixed << "," << r7 << "," << mixed << "," << wrong << "," << peak / 4096.
                 << "\n";
        }
    }
}

int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run <seed>");
    string action = argv[1];
    bool check = action == "check", stats = action == "stats";
    auto kernels = methods;
    kernels.push_back("build");
    kernels.push_back("grow");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a(kernels, stats);
    if (stats)
        return 0;
    test(check || (action == "run" && argc == 3), "command");
    cout << setprecision(12);
    cout << (check ? "case,method,count,broad,extra,fixed,r7,mixed,wrong,peak\n"
                   : "case,round,method,us\n");
    mt19937 rng(check ? 0 : 1823 + stoul(argv[2]));
    auto order = scenes;
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    for (auto scene : order) {
        Field f(scene, false);
        layers(f);
        f.upload(a);
        if (check) {
            f.bounds();
            verify(a, f);
            continue;
        }
        using Job = pair<string, U>;
        vector<Job> jobs;
        map<Job, vector<float>> cached;
        for (U b : {1, 8})
            for (auto m : methods) {
                jobs.emplace_back(m, b);
                issue(a, m, N * b, false);
                auto v = static_cast<const float *>(a.ptr);
                cached[jobs.back()].assign(v, v + N * b);
            }
        for (int r = -2; r < 5; r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (auto job : jobs) {
                auto [m, b] = job;
                double us = issue(a, m, N * b, false);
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
