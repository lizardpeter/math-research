// CPU data and kernels shared by the packet and reuse benchmarks.
#pragma once
#define NOMINMAX
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <intrin.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
using namespace std;
using U = uint32_t;
constexpr U N = 131072;
constexpr int samples = 64;
struct Buf {
    VkBuffer id;
    VkDeviceMemory mem;
};
struct Config {
    U mask;
};
void ok(VkResult r) {
    if (r != VK_SUCCESS)
        throw runtime_error("VkResult " + to_string(int(r)));
}
void test(bool c, const char *msg) {
    if (!c)
        throw runtime_error(msg);
}
U addr(U q, U fields) {
    return (q & ~31u) * fields + (q & 31u);
}
enum Scene { Flat, Ramp, Rough };
string label(Scene s) {
    return s == Flat ? "flat" : s == Ramp ? "ramp" : "rough";
}
struct Receiver {
    int start, x, y;
};
struct Data {
    U tiles;
    vector<int> depth, rowDepth, inputs, summary, answer;
    vector<Receiver> rowInputs;
    Data(Scene scene, bool scatter, U n)
        : tiles(n), depth(n * 64), rowDepth(n * 64), inputs(N * 3), summary(n * 6), answer(N),
          rowInputs(N) {
        // Transpose only within each 256-tile block. Same logical tiles and
        // depth tap addresses, different placement of the 32 difficult ones.
        mt19937 random(72031);
        for (U logical = 0; logical < n; logical++) {
            U t = logical & 255;
            U id = (logical & ~255u) + (scatter ? 8 * (t & 31) + (t >> 5) : t);
            bool hard = t < 32 || scene == Rough;
            int base = 32000 + int(random() % 4000);
            int dx = scene == Flat ? 0 : 4 + int(random() % 7);
            int dy = scene == Flat ? 0 : 4 + int(random() % 7);
            if (random() & 1)
                dx = -dx;
            if (random() & 1)
                dy = -dy;
            int offset = hard ? 0 : ((random() & 1) ? 10 : -10);
            for (U q = id; q < N; q += n) {
                int r = base + int((q / n) % 3) - 1;
                U a = addr(q, 3);
                inputs[a] = r;
                inputs[a + 32] = dx;
                inputs[a + 64] = dy;
                rowInputs[q] = {r, dx, dy};
            }
            for (int i = 0; i < 64; i++) {
                int x = i % 8, y = i / 8;
                int noise = int(random() % 5) - 2;
                if (scene == Rough)
                    noise *= 11;
                if (i == 0 || i == 7 || i == 56)
                    noise = 0;
                if (hard && i == 1)
                    noise = -3;
                if (hard && i == 2)
                    noise = 3;
                int s = base + offset + dx * x + dy * y + noise;
                depth[addr(id, 64) + 32 * i] = s;
                rowDepth[id * 64 + i] = s;
            }
        }
        // Independent scalar result and summaries constructed in 64-bit arithmetic.
        for (U id = 0; id < n; id++) {
            auto p = rowDepth.data() + id * 64;
            int dx = p[7] - p[0], dy = p[56] - p[0];
            int64_t lo = INT64_MAX, hi = INT64_MIN;
            for (int i = 0; i < 64; i++) {
                int64_t v = 7LL * p[i] - (i % 8) * dx - (i / 8) * dy;
                lo = min(lo, v);
                hi = max(hi, v);
            }
            U a = addr(id, 4);
            summary[a] = int(lo);
            summary[a + 32] = int(hi);
            summary[a + 64] = dx;
            summary[a + 96] = dy;
            auto mm = minmax_element(p, p + 64);
            a = 4 * n + addr(id, 2);
            summary[a] = *mm.first;
            summary[a + 32] = *mm.second;
        }
        for (U q = 0; q < N; q++) {
            auto r = rowInputs[q];
            auto p = rowDepth.data() + (q % n) * 64;
            int c = 0;
            for (int i = 0; i < 64; i++)
                c += int64_t(p[i]) >= int64_t(r.start) + r.x * (i % 8) + r.y * (i / 8);
            answer[q] = c;
        }
    }
};
__forceinline int proof(const Data &d, U q, bool plane) {
    auto r = d.rowInputs[q];
    auto p = d.summary.data() +
             (plane ? addr(q & (d.tiles - 1), 4) : 4 * d.tiles + addr(q & (d.tiles - 1), 2));
    int a = plane ? 7 : 1;
    int sx = (plane ? p[64] : 0) - a * r.x, sy = (plane ? p[96] : 0) - a * r.y;
    int low = p[0] - a * r.start + 7 * (min(0, sx) + min(0, sy));
    int high = p[32] - a * r.start + 7 * (max(0, sx) + max(0, sy));
    return 64 * int(low >= 0) - int((low < 0) & (high >= 0));
}
struct Counts {
    U decided = 0, range = 0, packets = 0;
};
Counts checkProof(const Data &d) {
    Counts c;
    for (U q = 0; q < N; q += 8) {
        bool done = true;
        for (U j = q; j < q + 8; j++) {
            int a = proof(d, j, false), b = proof(d, j, true);
            test((a < 0 || a == d.answer[j]) && (b < 0 || b == d.answer[j]), "Bad decision");
            c.range += a >= 0;
            c.decided += b >= 0;
            done &= b >= 0;
        }
        c.packets += done;
    }
    return c;
}

using V = __m256i;
inline V load8(const int *p) {
    return _mm256_loadu_si256(reinterpret_cast<const V *>(p));
}
inline void store8(int *p, V v) {
    _mm256_storeu_si256(reinterpret_cast<V *>(p), v);
}
inline V splat(int x) {
    return _mm256_set1_epi32(x);
}
inline V add(V x, V y) {
    return _mm256_add_epi32(x, y);
}
inline V sub(V x, V y) {
    return _mm256_sub_epi32(x, y);
}
inline V times7(V x) {
    return sub(_mm256_slli_epi32(x, 3), x);
}
inline V minimum(V a, V b) {
    return _mm256_min_epi32(a, b);
}
inline V maximum(V a, V b) {
    return _mm256_max_epi32(a, b);
}
inline V gt(V x, V y) {
    return _mm256_cmpgt_epi32(x, y);
}

__forceinline int countRowTile(const int *p, Receiver r) {
    V x = _mm256_mullo_epi32(splat(r.x), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    V line = add(splat(r.start), x), dy = splat(r.y), hits = splat(0);
    for (int y = 0; y < 8; y++) {
        hits = add(hits, gt(line, load8(p + 8 * y)));
        line = add(line, dy);
    }
    // Each failure contributed -1.
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(hits), _mm256_extracti128_si256(hits, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    return 64 + _mm_cvtsi128_si32(v);
}

// Scalar and one-tile-at-a-time AVX2. The latter uses 8 columns per register.
template <bool Simd, bool UsePlane> __declspec(noinline) void rowKernel(const Data &d, int *dst) {
#pragma loop(no_vector)
    for (U q = 0; q < N; q++) {
        if (UsePlane) {
            int hit = proof(d, q, true);
            if (hit >= 0) {
                dst[q] = hit;
                continue;
            }
        }
        auto r = d.rowInputs[q];
        auto p = d.rowDepth.data() + (q & (d.tiles - 1)) * 64;
        if constexpr (Simd) {
            dst[q] = countRowTile(p, r);
        } else {
            int c = 0;
#pragma loop(no_vector)
            for (int y = 0; y < 8; y++) {
                int start = r.start + y * r.y;
#pragma loop(no_vector)
                for (int x = 0; x < 8; x++)
                    c += p[y * 8 + x] >= start + r.x * x;
            }
            dst[q] = c;
        }
    }
}

// Other AVX2 layout. Each vector contains eight distinct tiles.
template <bool Plane> __declspec(noinline) void build8(Data &d) {
    for (U i = 0; i < d.tiles; i += 8) {
        auto a = d.depth.data() + addr(i, 64);
        auto b = d.summary.data() + (Plane ? addr(i, 4) : 4 * d.tiles + addr(i, 2));
        V dx = Plane ? sub(load8(a + 224), load8(a)) : splat(0);
        V dy = Plane ? sub(load8(a + 1792), load8(a)) : splat(0);
        V lo = splat(INT_MAX), hi = splat(INT_MIN), row = splat(0);
        for (int y = 0; y < 8; y++) {
            V pos = row;
            for (int x = 0; x < 8; x++) {
                V v = load8(a + (8 * y + x) * 32);
                if (Plane)
                    v = sub(times7(v), pos);
                lo = minimum(lo, v);
                hi = maximum(hi, v);
                pos = add(pos, dx);
            }
            row = add(row, dy);
        }
        store8(b, lo);
        store8(b + 32, hi);
        if (Plane) {
            store8(b + 64, dx);
            store8(b + 96, dy);
        }
    }
}

template <bool Min> inline int horizontal(V v) {
    auto combine = [](__m128i a, __m128i b) { return Min ? _mm_min_epi32(a, b) : _mm_max_epi32(a, b); };
    __m128i h = combine(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = combine(h, _mm_srli_si128(h, 8));
    h = combine(h, _mm_srli_si128(h, 4));
    return _mm_cvtsi128_si32(h);
}

// Native row layout for the hybrid path. No transpose of the depth array.
__declspec(noinline) void buildRows(Data &d) {
    for (U i = 0; i < d.tiles; i++) {
        auto p = d.rowDepth.data() + i * 64;
        auto b = d.summary.data() + addr(i, 4);
        int dx = p[7] - p[0], dy = p[56] - p[0];
        V base = _mm256_mullo_epi32(splat(dx), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        V lo = splat(INT_MAX), hi = splat(INT_MIN);
        for (int y = 0; y < 8; y++) {
            V v = sub(times7(load8(p + 8 * y)), base);
            lo = minimum(lo, v);
            hi = maximum(hi, v);
            base = add(base, splat(dy));
        }
        b[0] = horizontal<true>(lo);
        b[32] = horizontal<false>(hi);
        b[64] = dx;
        b[96] = dy;
    }
}

template <int Kind, bool Hybrid = false>
__declspec(noinline) void packetKernel(const Data &d, int *dst) {
    for (U q = 0; q < N; q += 8) {
        auto r = d.inputs.data() + addr(q, 3);
        U i = q & (d.tiles - 1);
        V line = load8(r), dx = load8(r + 32), dy = load8(r + 64);
        V fixed = splat(0), known = splat(0);
        if constexpr (Kind != 0) {
            auto p = d.summary.data() + (Kind == 2 ? addr(i, 4) : 4 * d.tiles + addr(i, 2));
            V zero = splat(0);
            V base = Kind == 2 ? times7(line) : line;
            V sx = Kind == 2 ? sub(load8(p + 64), times7(dx)) : sub(zero, dx);
            V sy = Kind == 2 ? sub(load8(p + 96), times7(dy)) : sub(zero, dy);
            V low = add(sub(load8(p), base), times7(add(minimum(sx, zero), minimum(sy, zero))));
            V high = add(sub(load8(p + 32), base), times7(add(maximum(sx, zero), maximum(sy, zero))));
            V lit = gt(low, splat(-1));
            known = _mm256_or_si256(lit, gt(zero, high));
            fixed = _mm256_and_si256(lit, splat(64));
            if (_mm256_movemask_epi8(known) == -1) {
                store8(dst + q, fixed);
                continue;
            }
        }
        if constexpr (Hybrid) {
            // Vectorize the proofs across tiles. Reassign the eight lanes to
            // columns within a single unresolved tile during fallback.
            store8(dst + q, fixed);
            unsigned long todo = 0xffu ^ unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(known)));
            while (todo) {
                unsigned long j;
                _BitScanForward(&j, todo);
                dst[q + j] =
                    countRowTile(d.rowDepth.data() + (i + j) * 64, {r[j], r[32 + j], r[64 + j]});
                todo &= todo - 1;
            }
            continue;
        }
        V hits = splat(64);
        auto a = d.depth.data() + addr(i, 64);
        for (int y = 0; y < 8; y++) {
            V ref = line;
            for (int x = 0; x < 8; x++) {
                hits = add(hits, gt(ref, load8(a + (8 * y + x) * 32)));
                ref = add(ref, dx);
            }
            line = add(line, dy);
        }
        if (Kind != 0)
            hits = _mm256_blendv_epi8(hits, fixed, known);
        store8(dst + q, hits);
    }
}

void cpuFeatures() {
    int r[4];
    __cpuid(r, 1);
    test((r[2] & (1 << 27)) && (_xgetbv(0) & 6) == 6, "OS must support AVX state");
    __cpuidex(r, 7, 0);
    test((r[1] & (1 << 5)) != 0, "AVX2 required");
}
