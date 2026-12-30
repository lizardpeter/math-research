#pragma once
#include "../shadow-reuse/device.hpp"
#include <numeric>

constexpr U batches = 8;
constexpr U flags = N * 3 * batches;
static_assert(N == 131072);
U indexOf(U id, U j) {
    return (id & ~31u) * 64 + (id & 31u) * 8 + (j / 8) * 256 + j % 8;
}

struct Stream {
    bool rough;
    vector<int> flat, source, inputs, truth;
    vector<U> rank;
    Stream(bool rough_) : rough(rough_), flat(64 * N), source(64 * N), inputs(4 * N * batches), rank(N) {
        vector<U> order(N);
        iota(order.begin(), order.end(), 0u);
        mt19937 rng(601);
        shuffle(order.begin(), order.end(), rng);
        vector<U> hard(N);
        for (U i = 0; i < N; ++i)
            hard[order[i]] = rough || i < N / 8;
        mt19937 positions(719);
        shuffle(order.begin(), order.end(), positions);
        for (U i = 0; i < N; ++i)
            rank[order[i]] = i;
        for (U id = 0; id < N; ++id) {
            int start = 24000 + int(rng() % 12000), dx = int(rng() % 23) - 11, dy = int(rng() % 23) - 11;
            for (U b = 0; b < batches; ++b) {
                U a = addr(id + b * N, 3);
                inputs[a] = start + int(rng() % 5) - 2;
                inputs[a + 32] = dx;
                inputs[a + 64] = dy;
            }
            for (U j = 0; j < 64; ++j) {
                int x = j % 8, y = j / 8;
                int residual = hard[id] ? int(rng() % 63) - 30 : 12 + int(rng() % 5) - 2;
                if (j == 0 || j == 7 || j == 56)
                    residual = hard[id] ? 0 : 12;
                if (hard[id] && j == 34)
                    residual = 38;
                if (hard[id] && j == 18)
                    residual = -10;
                int s = start + x * dx + y * dy + residual;
                flat[id * 64 + j] = s;
                source[indexOf(id, j)] = s;
            }
        }
    }
    int depth(U b, U tile, U j) const {
        int d = flat[64 * tile + j];
        if (inputs[flags + b * N + tile])
            d -= 24 + int(j % 2) + int((j / 8) % 2);
        return d;
    }
    void prepare(Device &g, bool scatter, U percent, bool verify) {
        U step = (N / 2 * percent + 50) / 100;
        if (verify)
            truth.resize(N * batches);
        for (U b = 0; b < batches; ++b) {
            U added = 0, removed = 0, mixed = 0, hardGroups = 0, changedGroups = 0;
            for (U i = 0; i < N; ++i) {
                // Move a half-domain window. Rank is a spatial permutation in the
                // scattered fixture, so the count of changed tiles stays fixed.
                U q = b * N + i;
                U pos = scatter ? rank[i] : i;
                int on = ((pos + N - (b * step) % N) % N) < N / 2;
                inputs[flags + q] = on;
                if (b) {
                    int prev = inputs[flags + q - N];
                    added += on > prev;
                    removed += on < prev;
                }
                if (!verify)
                    continue;
                U a = addr(q, 3);
                int total = 0;
                for (U j = 0; j < 64; ++j) {
                    int64_t ref = int64_t(inputs[a]) + int64_t(inputs[a + 32]) * (j % 8) +
                                  int64_t(inputs[a + 64]) * (j / 8);
                    total += int64_t(depth(b, i, j)) >= ref;
                }
                truth[q] = total;
                mixed += total > 0 && total < 64;
                if (i % 32 == 31) {
                    bool anyHard = false, anyChanged = false;
                    for (U z = q - 31; z <= q; ++z) {
                        anyHard |= (truth[z] > 0 && truth[z] < 64);
                        anyChanged |= !b || inputs[flags + z] != inputs[flags + z - N];
                    }
                    hardGroups += anyHard;
                    changedGroups += anyChanged;
                }
            }
            test(!b || (added == step && removed == step), "Wrong moving boundary");
            if (verify) {
                test(mixed == (rough ? N : N / 8), "Wrong fallback count");
                cout << (rough ? "rough" : "ramp") << "," << (scatter ? "scattered" : "bands") << ","
                     << percent << "," << b << "," << added << "," << removed << "," << mixed << ","
                     << hardGroups << "," << changedGroups << "\n";
            }
        }
        g.start();
        g.upload(0, 0, source.data(), 64 * N);
        g.upload(1, 64 * N, inputs.data(), U(inputs.size()));
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    void checkFinal(Device &g, bool bounds) const {
        g.start();
        g.readback(5, 64 * g.bytes);
        g.submit();
        auto p = static_cast<const int *>(g.ptr);
        U b = batches - 1;
        for (U id = 0; id < N; ++id)
            for (U j = 0; j < 64; ++j)
                test(p[indexOf(id, j)] == depth(b, id, j), "Final depth mismatch");
        if (!bounds)
            return;
        g.start();
        g.readback(2, 4 * g.bytes);
        g.submit();
        for (U id = 0; id < N; ++id) {
            int64_t dx = depth(b, id, 7) - depth(b, id, 0), dy = depth(b, id, 56) - depth(b, id, 0);
            int64_t low = INT64_MAX, high = INT64_MIN;
            for (U j = 0; j < 64; ++j) {
                int64_t v = 7LL * depth(b, id, j) - int64_t(j % 8) * dx - int64_t(j / 8) * dy;
                low = min(low, v);
                high = max(high, v);
            }
            U a = addr(id, 4);
            test(p[a] == low && p[a + 32] == high && p[a + 64] == dx && p[a + 96] == dy,
                 "Final summary mismatch");
        }
    }
};
