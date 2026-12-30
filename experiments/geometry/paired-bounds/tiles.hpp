#pragma once
#include "../../hardware/shadow-updates/stream.hpp"

struct Tiles {
    string scene;
    vector<int> original, layout, receiver, truth;
    U uniform = 0;
    Tiles(string name, bool check, U seed = 60491)
        : scene(name), original(64 * N), layout(64 * N), receiver(3 * N * batches) {
        vector<U> dest(N);
        iota(dest.begin(), dest.end(), 0u);
        if (name == "shuffle") {
            mt19937 perm(19349);
            shuffle(dest.begin(), dest.end(), perm);
        }
        mt19937 gen(seed);
        for (U logical = 0; logical < N; logical++) {
            U id = dest[logical];
            // The two mixture cases differ only by a bijection of whole tiles.
            bool mix = name == "blocks" || name == "shuffle";
            bool flat = name == "flatSpike" || (mix && logical < N / 2);
            bool rough = name == "rough" || (mix && ((logical / 32) % 8 == 7));
            bool origin = flat || name == "badOrigin", edges = name == "badEdges";
            int center = 24000 + int(gen() % 12000), sign = (gen() & 1) ? 1 : -1;
            int vx = (gen() & 1) ? 1 : -1, vy = (gen() & 1) ? 1 : -1;
            int dx = flat ? 0 : vx * int(6 + gen() % 6), dy = flat ? 0 : vy * int(6 + gen() % 6);
            int shift = 9, curve = 0, step = 0;
            if (name == "patches") {
                dx = int(gen() % 17) - 8;
                dy = int(gen() % 17) - 8;
                curve = int(gen() % 7) - 3;
                shift = int(gen() % 25);
                step = int(gen() % 30);
            }
            for (U b = 0; b < batches; b++) {
                U r = addr(b * N + id, 3);
                receiver[r] = center + int(gen() % 5) - 2;
                receiver[r + 32] = dx;
                receiver[r + 64] = dy;
                if (name == "patches") {
                    receiver[r + 32] += int(gen() % 3) - 1;
                    receiver[r + 64] += int(gen() % 3) - 1;
                }
            }
            for (int j = 0; j < 64; j++) {
                int x = j % 8, y = j / 8;
                int z = shift + int(gen() % 3) - 1;
                if (j == 0 || j == 7 || j == 56)
                    z = shift;
                if (j == 0 && origin)
                    z += 18;
                if (edges && (j == 31 || j == 63 || j == 14))
                    z += 18;
                if (name == "patches") {
                    z += curve * ((x - 3) * (x - 3) + (y - 3) * (y - 3)) / 5;
                    if (x + 2 * y < 4)
                        z += step;
                }
                if (rough)
                    z = j == 24 ? -16 : j == 25 ? 16 : int(gen() % 63) - 31;
                int d = center + dx * x + dy * y + sign * z;
                test(d >= 0 && d <= 65535, "depth out of range");
                original[id * 64 + j] = layout[indexOf(id, j)] = d;
            }
        }
        if (check)
            reference();
    }
    void reference() {
        uniform = 0;
        truth.resize(N * batches);
        for (U q = 0; q < N * batches; q++) {
            U r = addr(q, 3), p = (q % N) * 64;
            int count = 0;
            for (int j = 0; j < 64; j++) {
                int64_t receiverDepth = int64_t(receiver[r]) + (j % 8) * int64_t(receiver[r + 32]) +
                                        (j / 8) * int64_t(receiver[r + 64]);
                count += original[p + j] >= receiverDepth;
            }
            truth[q] = count;
            uniform += count == 0 || count == 64;
        }
    }
    void upload(Device &g) {
        g.start();
        g.upload(0, 0, layout.data(), 64 * N);
        g.upload(1, 64 * N, receiver.data(), 3 * N * batches);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
};
