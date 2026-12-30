#include "field.hpp"
#include <tuple>

const vector<string> scenes{"open","shuffle","contact","steps","rough","seam","repeat"};
struct Path {
    int k;
    string name;
    int proof;
    string shader() const {return name + to_string(k);}
};

void build(Atlas &a, int proof) {
    a.runShader("build", Atlas::tiles);
    a.sync();
    if (proof == 2) {
        a.runShader("extend", Atlas::tiles);
        a.sync();
    }
}

void clear(Atlas &a, U slot) {
    vkCmdFillBuffer(a.cb, a.bufs[slot].id, 0, VK_WHOLE_SIZE, 0xffffffff);
    a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void verifyBounds(Atlas &a, const Field &f) {
    for (U j = 1; j <= 2; ++j) {
        a.start();
        clear(a,1);
        clear(a,2);
        a.bindAll();
        build(a,2);
        a.readback(j, Atlas::tiles * 8);
        a.submit();
        const auto &ref = j == 1 ? f.tile : f.wide;
        auto v = static_cast<const float *>(a.ptr);
        for (U i = 0; i < Atlas::tiles; i++)
            test(v[2*i]*65536 == ref[i].low && v[2*i+1]*65536 == ref[i].high, "Summary mismatch");
    }
}

string diag(int k, int j) {return "decision" + to_string(j+3) + "_" + to_string(k);}

void verifyRoutes(Atlas &a, int k, const Census &c) {
    for (int j = 0; j < 2; j++) {
        a.start();
        clear(a,3);
        a.bindAll();
        build(a,j+1);
        a.runShader(diag(k,j),Atlas::total);
        a.readback(3,4 * Atlas::total);
        a.submit();
        auto v = static_cast<const float *>(a.ptr);
        for (U i = 0; i < Atlas::total; i++)
            test(v[i] == c.route[j][i], "Decision mismatch");
    }
}

double sequence(Atlas &a, const Path &path, U count, bool check) {
    a.start();
    if (check) {
        clear(a,1);
        clear(a,2);
        clear(a,3);
    }
    a.beginTime();
    a.bindAll();
    if (path.proof)
        build(a,path.proof);
    a.runShader(path.shader(),count);
    a.endTime();
    if (check)
        a.readback(3,4 * count);
    a.submit();
    return a.elapsed();
}

void verifyFilters(Atlas &a, const Field &f, int k, const vector<Path> &paths) {
    auto c = f.oracle(k);
    verifyRoutes(a,k,c);
    for (U b : {1,4,8}) {
        U count = N * b;
        double sum = 0, peak = 0;
        U mistakes = 0, large = 0, checked = 0;
        for (const auto &p : paths) {
            if (p.k != k)
                continue;
            sequence(a,p,count,true);
            auto v = static_cast<const float *>(a.ptr);
            for (U i = 0; i < count; i++) {
                test(isfinite(v[i]), "Missing output");
                if (p.name == "quick") {
                    double delta = abs(double(v[i]) - c.target[i]) / (k*k*256);
                    sum += delta;
                    peak = max(peak,delta);
                    mistakes += delta > 0;
                    large += delta > 1.0/4096;
                } else if (v[i] != c.target[i]) {
                    auto q = f.inputs[i];
                    cerr << f.scene << " " << p.shader() << " i=" << i << " x=" << q.cx()
                         << " y=" << q.cy() << " phase=" << q.phase << " ref=" << q.z()
                         << " got " << v[i] << " expected " << c.target[i] << "\n";
                    throw runtime_error("Filter mismatch");
                }
            }
            checked += p.name != "quick";
        }
        cout << f.scene << "," << f.seed << "," << k << "," << b << "," << checked << ","
             << mistakes << "," << large << "," << sum / count << "," << peak;
        if (b == 8)
            cout << "," << c.partial << "," << c.cross << "," << c.bleed << "," << c.invalid << ","
                 << c.ties << "," << c.nearZ << "," << c.farZ << "," << c.solved[0] << ","
                 << c.solved[1] << "," << c.busy[0] << "," << c.busy[1];
        else
            cout << ",,,,,,,,,,,";
        cout << "\n";
    }
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "Use stats, check or run seed");
    string mode = argv[1];
    bool stats = mode == "stats", check = mode == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && mode == "run"), "Arguments");
    vector<string> kernels{"build","extend"};
    vector<Path> paths;
    ifstream manifest("methods.txt");
    for (Path p; manifest >> p.k >> p.name >> p.proof;) {
        paths.push_back(p);
        kernels.push_back(p.shader());
    }
    test(!paths.empty(), "Empty shader list");
    for (int k : {1,3,7})
        for (int j = 0; j < 2; j++)
            kernels.push_back(diag(k,j));
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a(kernels,stats);
    if (stats)
        return 0;
    cout << setprecision(12);
    if (check)
        cout << "scene,seed,k,batches,exact_methods,quick_diff,quick_over,quick_mae,quick_max,"
             << "mixed,border,bleed,unsafe,equal,near,far,test_solved,wide_solved,test_busy,wide_busy\n";
    else
        cout << "scene,k,batches,round,method,total_us\n";
    mt19937 rng(check ? 123 : stoul(argv[2]));
    auto order = scenes;
    shuffle(order.begin(),order.end(),rng);
    for (const auto &scene : order) {
        Field f(scene,check);
        f.upload(a);
        if (check) {
            verifyBounds(a,f);
            for (int k : {1,3,7})
                verifyFilters(a,f,k,paths);
            continue;
        }
        vector<pair<Path,U>> cases;
        for (auto p : paths)
            for (U batches : {1,4,8})
                cases.push_back({p,batches});
        for (int r = -2; r < 5; r++) {
            shuffle(cases.begin(),cases.end(),rng);
            for (const auto &[p,batches] : cases) {
                double us = sequence(a,p,batches*N,false);
                if (r >= 0)
                    cout << scene << "," << p.k << "," << batches << "," << r << ","
                         << p.name << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &error) {
    cerr << error.what() << "\n";
    return 1;
}
