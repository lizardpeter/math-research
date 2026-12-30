#pragma once
#include "device.hpp"

constexpr U maxBatches = 16;
constexpr U sizes[] = {1, 2, 3, 4, 8, 16};
struct Batch {
    vector<Receiver> rows = vector<Receiver>(N);
    vector<int> packet = vector<int>(3 * N);
};

// The conversion is part of the timed path for packedFromRows.
__declspec(noinline) void convert(const vector<Receiver> &rows, vector<int> &packet) {
    for (U i = 0; i < N; i += 32) {
        auto p = packet.data() + i * 3;
        for (U j = 0; j < 32; j++) {
            p[j] = rows[i + j].start;
            p[32 + j] = rows[i + j].x;
            p[64 + j] = rows[i + j].y;
        }
    }
}

struct Sequence {
    Data d;
    vector<Batch> batches;
    vector<int> truth;
    Sequence(Scene s, bool scattered, bool verify) : d(s, scattered, N), batches(maxBatches) {
        mt19937 rng(24017);
        for (U b = 0; b < maxBatches; b++) {
            auto &batch = batches[b];
            for (U q = 0; q < N; q++) {
                Receiver r = d.rowInputs[q];
                // Batch zero exactly replays the prior 32 MiB fixture.
                if (b)
                    r.start += int(rng() % 5) - 1;
                batch.rows[q] = r;
            }
            convert(batch.rows, batch.packet);
        }
        if (verify) {
            truth.resize(maxBatches * N);
            for (U b = 0; b < maxBatches; b++) {
                for (U q = 0; q < N; q++)
                    truth[b * N + q] = reference(q, b);
            }
            test(equal(d.answer.begin(), d.answer.end(), truth.begin()), "Batch zero mismatch");
        }
    }
    int reference(U q, U batch) const {
        Receiver r = batches[batch].rows[q];
        const int *p = d.rowDepth.data() + 64 * q;
        int answer = 0;
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
                answer +=
                    int64_t(p[8 * y + x]) >= int64_t(r.start) + int64_t(r.x) * x + int64_t(r.y) * y;
        return answer;
    }
    // A single texel crosses the comparison threshold. Both fitted corners
    // and off-plane texels must invalidate the previous proof.
    void flip(U q, U tap) {
        for (U b = 0; b < maxBatches; b++)
            test(truth[b * N + q] == 0 || truth[b * N + q] == 64, "Need a previously uniform tile");
        int sign = truth[q] == 0 ? 1 : -1;
        int delta = sign * 80;
        d.rowDepth[64 * q + tap] += delta;
        d.depth[addr(q, 64) + 32 * tap] += delta;
        for (U b = 0; b < maxBatches; b++) {
            int changed = reference(q, b);
            test(changed == truth[b * N + q] + sign, "One changed depth should flip one answer");
            truth[b * N + q] = changed;
        }
    }
};
