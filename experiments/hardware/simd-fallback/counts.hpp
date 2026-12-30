#pragma once
#include "../shadow-packets/packets.hpp"

__forceinline int reduce64(V a, V b) {
    auto lo = U(_mm256_movemask_epi8(a));
    auto hi = U(_mm256_movemask_epi8(b));
    return 64 - int(__popcnt64(lo | (uint64_t(hi) << 32)));
}
// The order within the two masks is irrelevant for a population count.
__forceinline int pop32(const int *p, Receiver r) {
    V x = _mm256_mullo_epi32(splat(r.x), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    V line = add(splat(r.start), x), dy = splat(r.y);
    auto two = [&](int y) {
        V a = gt(line, load8(p + 8 * y));
        line = add(line, dy);
        V b = gt(line, load8(p + 8 * y + 8));
        line = add(line, dy);
        return _mm256_packs_epi32(a, b);
    };
    V a = two(0);
    V b = two(2);
    V c = two(4);
    V e = two(6);
    return reduce64(_mm256_packs_epi16(a, b), _mm256_packs_epi16(c, e));
}
