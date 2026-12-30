#include "motion.hpp"

const vector<string> names = {"avx2",   "events", "grid",  "grid2",  "grid4",  "grid8",
                              "grid16", "grid32", "skin8", "skin16", "skin32", "skip8",
                              "skip16", "skip32", "span8", "span16", "span32"};
int main(int argc, char **argv) try {
    int rounds = argc == 2 ? stoi(argv[1]) : 7;
    if (rounds < 1)
        throw runtime_error("Expected positive rounds");
    cout << "scene,round,method,total_us,tick_p95_us,peak_us,tests,contacts,builds,max_pending\n";
    for (auto s : tests) {
        auto frames = generate(s);
        vector<Pairs> truth;
        for (const auto &f : frames)
            truth.push_back(oracle(f));
        if (s.drift) {
            auto sparse = generate(tests[0]);
            for (int t = 0; t < T; ++t)
                if (oracle(sparse[t]) != truth[t])
                    throw runtime_error("Translation changed contacts");
        }
        vector<Workspace> workers(names.size());
        mt19937 rng(881);
        vector<int> order;
        for (int k = 0; k < int(names.size()); k++)
            order.push_back(k);
        for (int round = -2; round < rounds; round++) {
            shuffle(order.begin(), order.end(), rng);
            for (auto m : order) {
                auto &w = workers[m];
                int k = m >= 2 && m < 8 ? 1 << (m - 2) : 1;
                int skin = m >= 8 ? 8 << ((m - 8) % 3) : 0;
                Stats stat;
                array<double, T> ticks;
                auto start = Clock::now();
                w.reset();
                for (int t = 0; t < T; t++) {
                    auto before = Clock::now();
                    auto &f = frames[t];
                    w.output.clear();
                    if (m == 0) {
                        avx(f, w.output);
                        stat.tests += N * (N - 1) / 2;
                    } else if (m == 1)
                        w.events(f, s, t, stat);
                    else
                        w.grid(f, s, k, t, stat, skin, m >= 11, m >= 14);
                    stat.contacts += w.output.size();
                    if (round == -2) {
                        sort(w.output.begin(), w.output.end());
                        if (w.output != truth[t])
                            throw runtime_error("Mismatched pair list");
                    }
                    ticks[t] = chrono::duration<double, micro>(Clock::now() - before).count();
                }
                auto total = chrono::duration<double, micro>(Clock::now() - start).count();
                sort(ticks.begin(), ticks.end());
                if (round >= 0)
                    cout << s.name << "," << round << "," << names[m] << "," << total << ","
                         << ticks[(95 * T + 99) / 100 - 1] << "," << ticks.back() << "," << stat.tests
                         << "," << stat.contacts << "," << stat.builds << "," << stat.maxPending << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
