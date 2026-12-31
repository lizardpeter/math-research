#include "order.hpp"

#ifdef PROBE
Fixture makeScene(string scene, U n) {
    Fixture f(scene == "fineDepth" ? "thin" : (scene == "clutter" ? "rough" : "broad"));
    mt19937 r(623018);
    for (U i = 0; i < n; i++) {
        auto &q = f.queries[i];
        U x = q.xy & 65535, y = q.xy >> 16;
        q.xy = ((x + 19) & 2047) | (((y + 57) & 2047) << 16);
        if (scene == "varied")
            q.radius = (r() & 1u) ? .1375f : .0175f;
    }
    if (scene == "linear")
        return f;
    if (scene == "block64" || scene == "block512") {
        U block = scene == "block64" ? 64 : 512;
        vector<U> ids(n / block);
        iota(ids.begin(), ids.end(), 0);
        shuffle(ids.begin(), ids.end(), r);
        auto copy = f.queries;
        for (U i = 0; i < n; ++i)
            f.queries[i] = copy[block * ids[i / block] + i % block];
    } else if (scene.substr(0, 3) == "one") {
        U stride = U(stoul(scene.substr(3)));
        vector<U> picked(n / stride);
        for (U i = 0; i < picked.size(); ++i)
            picked[i] = stride * i + r() % stride;
        auto source = picked;
        shuffle(source.begin(), source.end(), r);
        auto copy = f.queries;
        for (U i = 0; i < picked.size(); ++i)
            f.queries[picked[i]] = copy[source[i]];
    } else
        shuffle(f.queries.begin(), f.queries.begin() + n, r);
    return f;
}

array<U, 3> expectedOrder(const Fixture &f, U n) {
    U nearby = 0, distant = 0;
    auto separated = [&](U i, U j, int x, int y) {
        U a = f.queries[i].xy, b = f.queries[j].xy;
        return abs(int(a & 65535) - int(b & 65535)) > x || abs(int(a >> 16) - int(b >> 16)) > y;
    };
    for (U j = 0; j < 256; ++j) {
        U step = n / 256;
        U i = j * step + ((j * 811 + 17) % (step / 32)) * 32 + (13 * j + j / 16 + 11) % 31;
        nearby += separated(i, i + 1, 32, 32);
        distant += separated(i, (i + 128) % n, 384, 64);
    }
    return {nearby >= 16 ? 5u : (distant >= 96 ? 7u : 0u), nearby, distant};
}
#else
Fixture makeScene(string scene, U n) {
    Fixture f(scene == "contactShuffle" ? "contact" : "broad");
    mt19937 rng(81099);
    if (scene == "mix" || scene == "mixShuffle" || scene == "repeat") {
        for (U i = 0; i < n; ++i) {
            if (scene == "repeat")
                f.queries[i].xy = f.queries[i / 16 * 16].xy;
            f.queries[i].radius = (rng() & 1u) ? .125f : .01f;
        }
    }
    // Permute exactly the active prefix so the two count comparisons are paired.
    mt19937 order(80123);
    if (scene == "packet" || scene == "patch") {
        U width = scene == "packet" ? 128 : 8;
        vector<U> slots(n / width);
        iota(slots.begin(), slots.end(), 0);
        shuffle(slots.begin(), slots.end(), order);
        auto original = f.queries;
        for (U i = 0; i < slots.size(); i++)
            for (U k = 0; k < (scene == "packet" ? 128 : 1); k++)
                f.queries[width * i + k] = original[width * slots[i] + k];
    }
    if (scene == "shuffle" || scene == "mixShuffle" || scene == "contactShuffle" || scene == "repeat")
        shuffle(f.queries.begin(), f.queries.begin() + n, order);
    return f;
}

#endif
U grouping(U j, const Input &q) {
    U x = q.xy & 65535, y = q.xy >> 16, cost = q.radius >= .09f;
    U tile = (x >> 6) + 32 * (y >> 6);
    switch (j) {
    case 0:
        return (x >> 10) + 2 * (y >> 10);
    case 1:
        return cost;
    case 2:
        return (x >> 7) + 16 * (y >> 7);
    case 3:
        return tile;
    case 4:
        return (x >> 5) + 64 * (y >> 5);
    default:
        return 2 * tile + cost;
    }
}

void verifyOrder(Order &a, Fixture &f, const string &name, U n, const vector<float> &ref) {
    verifyLevels(a, f);
    for (auto m : methods81) {
        vector<U> ids(n);
        auto key = find(keys81.begin(), keys81.end(), m);
#ifdef PROBE
        auto decision = expectedOrder(f, n);
        if (m == "auto")
            key = keys81.begin() + (decision[0] == 5 ? 4 : decision[0] == 7 ? 2 : keys81.size());
#endif
        if (key != keys81.end())
            ids = a.ids(m, n);
        else
            iota(ids.begin(), ids.end(), 0);
        vector<bool> used(n);
        array<U, 1024> last{};
        U prev = 0, unique = 0, mixed = 0, prevCost = 0, groups = 0;
        bool both = false;
        for (U i = 0; i < n; i++) {
            U id = ids[i];
            test(id < n && !used[id], "invalid permutation");
            used[id] = true;
            auto &q = f.queries[id];
            if (key != keys81.end()) {
                U here = grouping(U(key - keys81.begin()), q);
                test(here >= prev, "bin order");
                groups += i == 0 || here != prev;
                prev = here;
            }
            U cell = grouping(3, q);
            if (last[cell] != i / 32 + 1)
                unique++;
            last[cell] = i / 32 + 1;
            if (i % 32 == 0) {
                both = false;
                prevCost = grouping(1, q);
            } else
                both = both || prevCost != grouping(1, q);
            if (i % 32 == 31)
                mixed += both;
        }
        a.evaluate(m, n, true);
        auto ptr = static_cast<const float *>(a.ptr);
        U wrong = 0;
        for (U i = 0; i < n; ++i) {
            test(ptr[i] >= 0 && ptr[i] <= 1, "invalid output");
            wrong += memcmp(ptr + i, &ref[i], 4) != 0;
        }
        cout << name << ',' << m << ',' << n << ',' << groups << ',' << unique << ',' << mixed << ','
             << wrong
#ifdef PROBE
             << ',' << decision[0] << ',' << decision[1] << ',' << decision[2]
#endif
             << endl;
#ifdef PROBE
        if (m == "auto")
            test(a.decision() == decision, "GPU selection");
#endif
        test(wrong == 0, "reference mismatch");
    }
}

int main(int argc, char **argv) try {
    test(argc >= 2, "check, stats or run seed");
    string mode = argv[1];
    bool check = mode == "check", stats = mode == "stats";
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Order a(stats);
    if (stats)
        return 0;
    test(check || (mode == "run" && argc == 3), "command");
    cout << setprecision(12);
#ifdef PROBE
    cout << (check ? "case,method,count,groups,cells,mixed,wrong,shift,near,far\n"
                   : "case,round,method,us\n");
#else
    cout << (check ? "case,method,count,groups,cells,mixed,wrong\n" : "case,round,method,us\n");
#endif
    mt19937 rng(check ? 0 : 8102 + stoul(argv[2]));
    vector<pair<string, U>> cases;
    for (auto &scene : scenes81)
        for (U b : {1, 8})
            cases.emplace_back(scene, b);
    if (!check)
        shuffle(cases.begin(), cases.end(), rng);
    for (auto &job : cases) {
        auto [scene, b] = job;
        U n = N * b;
        auto f = makeScene(scene, n);
        f.stage(a);
        prepareCache(a, f.side);
        a.evaluate("full", n, true);
        auto p = static_cast<float *>(a.ptr);
        vector<float> ref(p, p + n);
        string name = scene + to_string(b);
        if (check) {
            verifyOrder(a, f, name, n, ref);
            continue;
        }
        auto order = methods81;
        for (int r = -2; r < 5; ++r) {
            shuffle(order.begin(), order.end(), rng);
            for (auto &m : order) {
                double us = a.evaluate(m, n, false);
                test(memcmp(ref.data(), a.ptr, 4 * n) == 0, "timed result changed");
                if (r >= 0)
                    cout << name << ',' << r << ',' << m << ',' << us << '\n';
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
