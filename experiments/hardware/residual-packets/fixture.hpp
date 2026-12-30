#pragma once
#include "../shadow-reuse/device.hpp"
#include <numeric>
struct Layout {
    U bits, chunk, block, pad, shift;
};
struct Shader {
    string name;
    U view;
};
struct Path {
    string name;
    U tiles, hard, seed;
};
const vector<Path> paths{
    {"thin", N, 4, 71171},   {"half", N, 16, 97381},   {"groups", N, 16, 97381},
    {"all", N, 32, 71171},   {"repeat", N, 16, 61757}, {"small", 2048, 16, 61757},
    {"edges", N, 16, 31103}, {"bytes", N, 16, 31103},  {"wide", N, 16, 31103}};

struct Field {
    Path cfg;
    vector<int> inputs, summary;
    vector<U> expected, raw, hard;
    U above4 = 0, above8 = 0;
    explicit Field(Path s)
        : cfg(s), inputs(3 * N), summary(4 * s.tiles), expected(N), raw(64 * s.tiles), hard(N) {
        mt19937 rng(s.seed), locations(s.seed + 909);
        U n = s.tiles;
        vector<U> ids(n);
        iota(ids.begin(), ids.end(), 0u);
        if (s.name == "groups") {
            vector<U> order(n / 32);
            iota(order.begin(), order.end(), 0u);
            shuffle(order.begin(), order.end(), locations);
            for (U i = 0; i < n; i++)
                ids[i] = 32 * order[i / 32] + (i % 32);
        } else
            shuffle(ids.begin(), ids.end(), locations);
        for (U i = 0; i < n; i++) {
            U id = ids[i];
            bool mixed = i < n * s.hard / 32;
            int base = 18000 + int(rng() % 29000), dx = int(rng() % 31) - 15,
                dy = int(rng() % 31) - 15;
            int offset = mixed ? 0 : (rng() & 1 ? 23 : -23);
            int spread = 10;
            if (mixed && s.name == "edges")
                spread = i % 16 == 0 ? 256 : (i % 16 == 1 ? 16 : 15);
            if (mixed && s.name == "bytes")
                spread = i % 2 ? 16 : 255;
            if (mixed && s.name == "wide")
                spread = i % 2 ? 256 : 65535;
            U *d = raw.data() + 64 * id;
            for (int j = 0; j < 64; j++) {
                int eta = int(rng() % 7) - 3;
                if (j == 0 || j == 7 || j == 56)
                    eta = 0;
                if (j == 21)
                    eta = -(spread / 2);
                if (j == 33)
                    eta = spread - spread / 2;
                int z = base + offset + dx * (j % 8) + dy * (j / 8) + eta;
                if (spread == 65535 && (j == 21 || j == 33))
                    z = j == 21 ? 0 : 65535;
                test(z >= 0 && z <= 65535, "unsigned depth");
                d[j] = U(z);
            }
            int ax = (int(d[7]) - int(d[0])) / 7, ay = (int(d[56]) - int(d[0])) / 7;
            int lo = INT_MAX, hi = INT_MIN;
            for (int j = 0; j < 64; j++) {
                int z = int(d[j]) - ax * (j % 8) - ay * (j / 8);
                lo = min(lo, z);
                hi = max(hi, z);
            }
            test(spread == 65535 ? hi - lo >= 256 : hi - lo == spread, "range boundary");
            U a = addr(id, 4);
            summary[a] = lo;
            summary[a + 32] = hi;
            summary[a + 64] = ax;
            summary[a + 96] = ay;
            for (U q = id; q < N; q += n) {
                U k = addr(q, 3);
                int start = base + int((q / n) % 7) - 3;
                // Receiver slopes can differ from the fitted slopes.
                int rx = dx + int(rng() % 3) - 1, ry = dy + int(rng() % 3) - 1;
                inputs[k] = start;
                inputs[k + 32] = rx;
                inputs[k + 64] = ry;
                U hits = 0;
                for (int j = 0; j < 64; j++)
                    hits += int64_t(d[j]) >=
                            int64_t(start) + int64_t(rx) * (j % 8) + int64_t(ry) * (j / 8);
                expected[q] = hits;
                int low = start - lo + 7 * (min(0, rx - ax) + min(0, ry - ay));
                int high = start - lo + 7 * (max(0, rx - ax) + max(0, ry - ay));
                bool unresolved = high > 0 && low <= hi - lo;
                test(unresolved == mixed, "proof fraction");
                test(unresolved || (high <= 0 ? hits == 64 : hits == 0),
                     "incorrect classification");
                hard[q] = unresolved;
                above4 += unresolved && hi - lo > 15;
                above8 += unresolved && hi - lo > 255;
            }
        }
    }
    vector<U> encode(Layout v) {
        U groups = cfg.tiles / v.block, parts = 64 / v.chunk, words = v.bits * v.chunk / 32;
        U stride = words * v.block + 4 * v.pad;
        vector<U> data(groups * parts * stride, 0);
        test(data.size() <= 64 * N, "descriptor size");
        for (U tile = 0; tile < cfg.tiles; tile++) {
            U a = addr(tile, 4);
            int lo = summary[a], hi = summary[a + 32], sx = summary[a + 64], sy = summary[a + 96];
            if (v.bits < 16 && hi - lo >= (1 << v.bits))
                continue;
            U k = (tile / v.block) * parts * stride + (tile % v.block) * words;
            for (U j = 0; j < 64; j++) {
                U rawValue = raw[64 * tile + j];
                int plane = lo + sx * int(j % 8) + sy * int(j / 8);
                U value = v.bits >= 16 ? rawValue : U(int(rawValue) - plane);
                U bit = v.bits * (j % v.chunk);
                U index = k + (j / v.chunk) * stride + bit / 32;
                test(index < data.size() && (v.bits == 32 || value < (1u << v.bits)), "packing");
                data[index] |= value << (bit % 32);
                U decoded = data[index] >> (bit % 32);
                test((v.bits >= 16 ? int(decoded) : int(decoded) + plane) == int(rawValue),
                     "round trip");
            }
        }
        return data;
    }
};
