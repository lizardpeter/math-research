#pragma once
#define NOMINMAX
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <immintrin.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

using U = uint32_t;
using Tick = chrono::steady_clock;
void insist(bool ok, const char *msg) {
    if (!ok)
        throw runtime_error(msg);
}

template <class Fixture>
int runSuite(int argc, char **argv, vector<string> scenes, const vector<string> &methods) try {
    insist(argc == 2 || argc == 3, "arguments");
    string command = argv[1];
    bool check = command == "check";
    insist((check && argc == 2) || (command == "run" && argc == 3), "check or run");
    mt19937 rng(74011 + (check ? 0 : stoul(argv[2])));
    shuffle(scenes.begin(), scenes.end(), rng);
    vector<int> jobs(methods.size());
    iota(jobs.begin(), jobs.end(), 0);
    cout << setprecision(12);
    if (check) {
        cout << "case,method,items,max_error";
#ifdef EXTRA_FIELDS
        cout << EXTRA_FIELDS;
#endif
        cout << "\n";
    } else cout << "case,round,method,us\n";
    for (auto &s : scenes) {
        Fixture fixture(s);
        for (int r = check ? 0 : -2; r < (check ? 1 : 5); r++) {
            shuffle(jobs.begin(), jobs.end(), rng);
            for (int m : jobs) {
                fixture.reset();
                auto start = Tick::now();
                fixture.run(m);
                double us = chrono::duration<double, micro>(Tick::now() - start).count();
                auto [items, error] = fixture.verify();
                if (check) {
                    cout << s << "," << methods[m] << "," << items << "," << error;
#ifdef EXTRA_FIELDS
                    fixture.details();
#endif
                    cout << "\n";
                }
                else if (r >= 0)
                    cout << s << "," << r << "," << methods[m] << "," << us << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
