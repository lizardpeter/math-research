#include "groups.hpp"

constexpr int blocks = 13, reps = 8, n = reps*views;
void require(bool ok, const char *message) {
    if (!ok)
        throw runtime_error(message);
}

// Positive areas count as real overlaps. Contacts within tolerance stay in
// the graph but the diagnostic counts them as unnecessary edges.
double area(const Poly &p) {
    double twice = 0;
    if (p.n >= 3)
        for (int i = 0; i < p.n; i++)
            twice += det(p.p[i],p.p[(i+1)%p.n]);
    return abs(twice)*.5;
}
void details(const Projection &p, const Graph &g) {
    int edges = 0, loose = 0, big = 0, cycles = 0;
    for (int i = 0; i < p.n; i++) {
        Poly a;
        overlapPoly(rectangle(patches[0]),p.tri[i],a);
        if (!(g.active & (1u<<i)))
            require(area(a) <= 1e-12,"missed blocker");
        for (int j = 0; j < i; j++) {
            Poly b;
            overlapPoly(a,p.tri[j],b);
            bool actual = area(b) > 1e-12;
            if (g.neighbors[i] & (1u<<j)) {
                edges++;
                loose += !actual;
            } else
                require(!actual,"excluded overlap");
        }
    }
    Mask seen = 0;
    for (int i = 0; i < g.n; i++) {
        Mask m = g.component[i];
        require(m && !(m & seen), "non-disjoint components");
        seen |= m;
        for (Mask bits = m; bits;) {
            int j = take(bits);
            require((g.neighbors[j] & ~m) == 0, "edge crosses components");
        }
        big += __popcnt(m) > 2;
        cycles += g.triangle(m);
    }
    require(seen == g.active, "missing component");
    cout << "," << edges << "," << loose << "," << g.n << "," << big << "," << cycles;
}

int main(int argc, char **argv) try {
    require(argc == 2, "Use check or a timing seed");
    bool check = string(argv[1]) == "check";
    mt19937 rng(check ? 29423 : stoul(argv[1]));
    vector<Solver> methods;
    for (int m = 0; m < int(labels40.size()); m++)
        methods.push_back(Solver(m));
    cout << setprecision(17);
    if (check) {
        cout << "scene,view,n,truth,full";
        for (auto prefix : {"box","sat"})
            for (auto k : {"edges","false","parts","large","triples"})
                cout << "," << prefix << "_" << k;
        for (auto name : labels40)
            cout << "," << name;
        cout << "\n";
    } else
        cout << "scene,round,method,batch_ns\n";

    auto order = cases;
    if (!check)
        shuffle(order.begin(),order.end(),rng);
    for (auto &name : order) {
        array<Scene,views> world;
        array<double,views> truth;
        for (int i = 0; i < views; i++) {
            auto &s = world[i];
            s = makeScene(name,i);
            if (!check) {
                truth[i] = solve(s,Clipping);
                continue;
            }
            auto ref = verify(s,rng);
            auto p = project(s);
            Graph box, sat;
            box.connect<false>(p);
            sat.connect<true>(p);
            box.partition();
            sat.partition();
            cout << name << "," << i << "," << s.n << "," << ref.truth << "," << ref.full;
            details(p,box);
            details(p,sat);
            for (auto m : methods) {
                double value = solve(s,m);
                double err = abs(value-ref.truth);
                if (!(err < 1e-9)) {
                    cerr << name << " view " << i << " " << labels40[m] << " " << value << " vs "
                         << ref.truth << "\n";
                    throw runtime_error("integration mismatch");
                }
                cout << "," << err;
            }
            cout << "\n";
        }
        if (check)
            continue;

        array<int,n> schedule;
        array<double,n> out;
        for (int i = 0; i < n; i++)
            schedule[i] = i%views;
        for (int r = -2; r < blocks; ++r) {
            shuffle(schedule.begin(),schedule.end(),rng);
            shuffle(methods.begin(),methods.end(),rng);
            for (auto m : methods) {
                auto start = chrono::steady_clock::now();
                for (int i = 0; i < n; i++)
                    out[i] = solve(world[schedule[i]],m);
                auto stop = chrono::steady_clock::now();
                auto elapsed = chrono::duration_cast<chrono::nanoseconds>(stop-start).count();
                for (int i = 0; i < n; i++)
                    require(abs(out[i]-truth[schedule[i]])<1e-9,"timing check");
                if (r >= 0)
                    cout << name << "," << r << "," << labels40[m] << "," << elapsed << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
