#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <immintrin.h>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;
struct Method {
    string name;
    void (*eval)(const int *, int, const int *, int *);
};
int horizontal(__m256i v) {
    auto a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_hadd_epi32(a, a);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(a, a));
}

// An exact integer histogram. Build it and visit only the required prefix.
__declspec(noinline) void hist(const int *z, int count, const int *t, int *out) {
    alignas(64) int bins[65536]{};
    for (int i = 0; i < count; i++)
        ++bins[z[i]];
    int low = 0, sum = 0;
    for (int j = 0; j < 24; j++) {
        for (; low < t[j]; low++)
            sum += bins[low];
        out[j] = count - sum;
    }
}
// Map each possible input directly to the number of thresholds it passes.
// Charge for constructing the map even when the next batch uses the same t.
template <int copies>
__declspec(noinline) void table(const int *z, int count, const int *t, int *out) {
    alignas(64) unsigned char key[65536];
    int low = 0;
    for (int i = 0; i < 24; i++) {
        fill(key + low, key + t[i], static_cast<unsigned char>(i));
        low = t[i];
    }
    fill(key + low, key + 65536, static_cast<unsigned char>(24));
    alignas(64) int bins[copies][32]{};
    for (int i = 0; i < count; i++)
        ++bins[i & (copies - 1)][key[z[i]]];
    int sum = 0;
    for (int j = 23; j >= 0; j--) {
        for (int lane = 0; lane < copies; lane++)
            sum += bins[lane][j + 1];
        out[j] = sum;
    }
}
#include "queries.hpp"
struct Fixture {
    string name;
    int count;
    unsigned seed;
    bool clustered;
};
int main(int argc, char **argv) try {
    if (argc != 2)
        throw runtime_error("pass a launch seed or check");
    bool check = string(argv[1]) == "check";
    auto order = methods;
    mt19937 shuf(check ? 12 : stoul(argv[1]));
    vector<Fixture> inputs{{"tiny", 4096, 46111, false},     {"medium", 65536, 46111, false},
                           {"large", 1048576, 46111, false}, {"repeat", 1048576, 68167, false},
                           {"pile", 1048576, 68167, true},   {"single", 1048576, 68167, true},
                           {"hot", 4096, 68167, true}};
    shuffle(inputs.begin(), inputs.end(), shuf);
    cout << "scene,method,round,n,count_sum,repeats,ns\n";
    for (const auto &scene : inputs) {
        int n = scene.count;
        mt19937 rng(scene.seed);
        array<int, 24> t{}, ref{};
        array<array<int, 24>, 64> out{};
        int repeats = n == 4096 ? 64 : n == 65536 ? 4 : 1;
        for (int &v : t)
            v = int(rng() % 65536);
        t[0] = 0;
        t[1] = 1;
        t[2] = 65535;
        t[3] = 32768;
        t[4] = 32767;
        t[5] = 32768;
        sort(t.begin(), t.end());
        vector<int> z(n);
        for (int &value : z)
            value = scene.clustered ? 32766 + int(rng() % 4) : int(rng() % 65536);
        if (scene.name == "single")
            fill(z.begin(), z.end(), 32768);
        for (int i = 0; i < 24; i++)
            z[i] = t[i];
        auto copy = z;
        sort(copy.begin(), copy.end());
        for (int i = 0; i < 24; i++)
            ref[i] = int(copy.end() - lower_bound(copy.begin(), copy.end(), t[i]));
        for (int round = -2; round < (check ? 1 : 9); round++) {
            shuffle(order.begin(), order.end(), shuf);
            for (auto &m : order) {
                for (int j = 0; j < repeats; j++)
                    out[j].fill(-1);
                auto start = chrono::steady_clock::now();
                for (int j = 0; j < repeats; j++)
                    m.eval(z.data(), n, t.data(), out[j].data());
                auto end = chrono::steady_clock::now();
                for (int j = 0; j < repeats; j++)
                    if (out[j] != ref)
                        throw runtime_error("count mismatch");
                if (round >= 0)
                    cout << scene.name << "," << m.name << "," << round << "," << n << ","
                         << accumulate(out[0].begin(), out[0].end(), 0ll) << "," << repeats << ","
                         << chrono::duration_cast<chrono::nanoseconds>(end - start).count() << "\n";
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
