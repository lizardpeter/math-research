#include "local.hpp"
#include <iomanip>

enum Kind { All, Fixed, Spread, Exceptions, Grid, Hierarchy };
struct Method {
    string name;
    Kind kind;
    int param, option;
};

vector<Method> variants() {
    vector<Method> m = {{"avx2", All, 0, 0}};
    for (int n : {1, 2, 4, 8, 16})
        m.push_back({"fixed" + to_string(n), Fixed, n, 0});
    for (int h : {8, 16, 32, 64})
        m.push_back({"span" + to_string(h), Spread, h, 0});
    for (int budget : {0, 4, 16, 32, 96})
        m.push_back({"except" + to_string(budget), Exceptions, 12, budget});
    m.push_back({"narrow", Exceptions, 8, 32});
    m.push_back({"wide", Exceptions, 16, 32});
    for (int h : {8, 12, 16}) {
        m.push_back({"local" + to_string(h), Grid, h, 0});
        m.push_back({"tree" + to_string(h), Hierarchy, h, 0});
    }
    for (int p : {8, 16}) {
        m.push_back({"stagger" + to_string(p), Grid, 12, p});
        m.push_back({"treeStagger" + to_string(p), Hierarchy, 12, p});
    }
    return m;
}

struct Worker {
    Workspace w;
    Trimmed trim;
    Local local;
    Bins bins;
    Tree tree;
    void tick(const Method &m, const Frame &f, Scenario s, int t, Counts &c) {
        w.output.clear();
        switch (m.kind) {
        case All:
            avx(f, w.output);
            c.tests += N * (N - 1) / 2;
            break;
        case Fixed:
            w.grid(f, s, m.param, t, c, 0, false, false);
            break;
        case Spread:
            w.grid(f, s, 1, t, c, m.param, true, true);
            break;
        case Exceptions:
            trim.tick(w, f, s, t, m.param, m.option, c);
            break;
        case Grid:
            local.tick(bins, w.output, f, s, t, m.param, m.option, c);
            break;
        case Hierarchy:
            local.tick(tree, w.output, f, s, t, m.param, m.option, c);
            break;
        }
        c.contacts += w.output.size();
    }

    void run(const Method &m, Trace trace, const vector<Frame> &frames, const vector<Pairs> &truth,
             int round) {
        auto s = trace.scenario();
        Counts c;
        array<double, T> us;
        auto start = Clock::now();
        w.reset();
        trim.clear();
        for (int t = 0; t < T; t++) {
            auto before = t ? Clock::now() : start;
            tick(m, frames[t], s, t, c);
            us[t] = chrono::duration<double, micro>(Clock::now() - before).count();
            if (round == -2) {
                sort(w.output.begin(), w.output.end());
                if (w.output != truth[t])
                    throw runtime_error("contact mismatch " + trace.name + " " + m.name + " " +
                                        to_string(t));
                if (m.kind == Hierarchy)
                    tree.validate();
                if (m.kind == Grid)
                    bins.validate();
            }
        }
        auto total = chrono::duration<double, micro>(Clock::now() - start).count();
        if (round < 0)
            return;
        auto initial = us[0], later = *max_element(us.begin() + 1, us.end());
        sort(us.begin(), us.end());
        cout << trace.name << "," << m.name << "," << round << "," << total << "," << us[121] << ","
             << initial << "," << later << "," << us.back() << "," << c.tests << "," << c.contacts
             << "," << c.builds << "," << c.maxPending << "," << c.outliers << "," << c.maxOutliers
             << "," << c.reinsert << "," << c.peakReinsert << "," << c.crossings << "," << c.nodeChecks
             << "\n";
    }
};

int main(int argc, char **argv) try {
    if (argc != 3)
        throw runtime_error("usage: bench rounds seed");
    int rounds = stoi(argv[1]);
    if (rounds < 0)
        throw runtime_error("negative rounds");
    mt19937 rng(stoul(argv[2]));
    cout << setprecision(10)
         << "scene,method,round,total,p95,first,later,peak,checks,contacts,builds,pending,exceptions,"
            "max_exceptions,insertions,peak_after_start,crossings,nodes\n";
    auto cases = traces;
    shuffle(cases.begin(), cases.end(), rng);
    auto methods = variants();
    vector<int> order(methods.size());
    iota(order.begin(), order.end(), 0);
    for (auto sc : cases) {
        auto frames = motion(sc);
        vector<Pairs> truth;
        for (auto &f : frames)
            truth.push_back(oracle(f));
        vector<Worker> workers(methods.size());
        for (int round = -2; round < rounds; round++) {
            shuffle(order.begin(), order.end(), rng);
            for (int k : order)
                workers[k].run(methods[k], sc, frames, truth, round);
        }
        cerr << sc.name << " passed\n";
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
