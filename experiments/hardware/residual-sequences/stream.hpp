#pragma once
#include "../residual-packets/fixture.hpp"

constexpr U maxBatches = 16;
struct Receivers : Field {
    vector<int> queries;
    vector<U> truth, source, bytes, nibbles;
    uint64_t sum = 0, changes = 0;
    explicit Receivers(Path p, bool verify)
        : Field(p), queries(3 * N * maxBatches), truth(N * maxBatches) {
        test(cfg.tiles == N, "one query per tile per batch");
        source = encode({16, 16, 32, 0, 0});
        if (verify) {
            bytes = encode({8, 32, 32, 0, 0});
            nibbles = encode({4, 64, 32, 0, 0});
        }
        // The first batch is the exact earlier workload. Later batches vary
        // the receiver plane while keeping the same set of unresolved tiles.
        const int shifts[]{-3, 3, -1, 1, -2, 2, 0};
        for (U t = 0; t < maxBatches; t++) {
            for (U q = 0; q < N; q++) {
                U i = addr(q, 3), b = addr(q, 4), j = 3 * N * t + i;
                int dx = summary[b + 64], dy = summary[b + 96];
                int sx = inputs[i + 32] - dx, sy = inputs[i + 64] - dy;
                for (U turn = 0; turn < t % 4; turn++) {
                    int tmp = sx;
                    sx = -sy;
                    sy = tmp;
                }
                int start = inputs[i] + 3 + shifts[t % 7], x = dx + sx, y = dy + sy;
                queries[j] = start;
                queries[j + 32] = x;
                queries[j + 64] = y;
                int lo = start + 7 * (min(sx, 0) + min(sy, 0));
                int hi = start + 7 * (max(sx, 0) + max(sy, 0));
                bool open = hi > summary[b] && lo <= summary[b + 32];
                test(open == bool(hard[q]), "proof mask changed");
                U hits = 0;
                for (int k = 0; k < 64; k++)
                    hits += int64_t(raw[64 * q + k]) >=
                            int64_t(start) + int64_t(x) * (k % 8) + int64_t(y) * (k / 8);
                if (t == 0)
                    test(hits == expected[q], "changed first camera");
                if (!open)
                    test(hits == (hi <= summary[b] ? 64u : 0u), "bad early result");
                sum += hits;
                changes += t > 0 && hits != truth[(t - 1) * N + q];
                truth[t * N + q] = hits;
            }
        }
    }
    void upload(Device &g) {
        g.start();
        g.upload(0, 0, source.data(), U(source.size()));
        g.upload(1, U(source.size()), queries.data(), U(queries.size()));
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
};
