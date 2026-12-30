#include "../shadow-packets/packets.hpp"
#include <numeric>

// An affine plane reaches each extreme at a corner. All receiver comparisons
// are representable after subtracting 32768 iff this check succeeds.
bool fits(Receiver r) {
    auto lo = int64_t(r.start) + 7LL * (int64_t(min(0, r.x)) + min(0, r.y));
    auto hi = int64_t(r.start) + 7LL * (int64_t(max(0, r.x)) + max(0, r.y));
    return lo >= 0 && hi <= 65535;
}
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
template <bool Blend = false> __forceinline int row16(const short *p, Receiver r) {
    V step = _mm256_set1_epi16(short(2 * r.y));
    V line = _mm256_set1_epi16(short(r.start - 32768));
    V x = _mm256_mullo_epi16(_mm256_set1_epi16(short(r.x)),
                             _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7));
    V odd = Blend ? _mm256_blend_epi32(_mm256_setzero_si256(), _mm256_set1_epi16(short(r.y)), 0xf0)
                  : _mm256_set_m128i(_mm_set1_epi16(short(r.y)), _mm_setzero_si128());
    line = _mm256_add_epi16(_mm256_add_epi16(line, x), odd);
    V a = _mm256_cmpgt_epi16(line, _mm256_loadu_si256((const V *)p));
    line = _mm256_add_epi16(line, step);
    V b = _mm256_cmpgt_epi16(line, _mm256_loadu_si256((const V *)(p + 16)));
    line = _mm256_add_epi16(line, step);
    V c = _mm256_cmpgt_epi16(line, _mm256_loadu_si256((const V *)(p + 32)));
    line = _mm256_add_epi16(line, step);
    V e = _mm256_cmpgt_epi16(line, _mm256_loadu_si256((const V *)(p + 48)));
    return reduce64(_mm256_packs_epi16(a, b), _mm256_packs_epi16(c, e));
}
__declspec(noinline) void convert(const int *src, short *dst, size_t n) {
    V center = splat(32768);
    for (size_t i = 0; i < n; i += 16) {
        V a = sub(load8(src + i), center), b = sub(load8(src + i + 8), center);
        V pack = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xd8);
        _mm256_storeu_si256((V *)(dst + i), pack);
    }
}
__declspec(noinline) void plain16(const Data &d, const short *depth, int *dst) {
    for (U q = 0; q < N; q++)
        dst[q] = row16(depth + 64 * (q & (d.tiles - 1)), d.rowInputs[q]);
}

__declspec(noinline) void plainBlend(const Data &d, const short *depth, int *dst) {
    for (U q = 0; q < N; q++)
        dst[q] = row16<true>(depth + 64 * (q & (d.tiles - 1)), d.rowInputs[q]);
}
__declspec(noinline) void plainPop(const Data &d, int *dst) {
    for (U q = 0; q < N; q++)
        dst[q] = pop32(d.rowDepth.data() + 64 * (q & (d.tiles - 1)), d.rowInputs[q]);
}

// All proof methods start with the same vector of eight query bounds.
// 0: rows, 1: gathers, 2: gather only on fully unresolved packets,
// 3: narrow, 4: rows + mask count, 5/6: dense override for rows/narrow,
// 7: narrow with a register blend instead of assembling two half vectors.
template <int Kind> __declspec(noinline) void resolve(const Data &d, const short *depth, int *dst) {
    for (U q = 0; q < N; q += 8) {
        auto r = d.inputs.data() + addr(q, 3);
        U i = q & (d.tiles - 1);
        V line = load8(r), dx = load8(r + 32), dy = load8(r + 64);
        auto p = d.summary.data() + addr(i, 4);
        V sx = sub(load8(p + 64), times7(dx)), sy = sub(load8(p + 96), times7(dy)), z = splat(0);
        V low = add(sub(load8(p), times7(line)), times7(add(minimum(sx, z), minimum(sy, z))));
        V high = add(sub(load8(p + 32), times7(line)), times7(add(maximum(sx, z), maximum(sy, z))));
        V lit = gt(low, splat(-1)), known = _mm256_or_si256(lit, gt(z, high));
        V fixed = _mm256_and_si256(lit, splat(64));
        unsigned long todo = 255u ^ unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(known)));
        if (!todo) {
            store8(dst + q, fixed);
            continue;
        }
        if (Kind == 1 || (Kind == 2 && todo == 255)) {
            V hits = splat(64), idx = _mm256_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448);
            auto start = d.rowDepth.data() + 64 * i;
            for (int y = 0; y < 8; y++) {
                V a = line;
                for (int x = 0; x < 8; x++) {
                    hits = add(hits, gt(a, _mm256_i32gather_epi32(start + 8 * y + x, idx, 4)));
                    a = add(a, dx);
                }
                line = add(line, dy);
            }
            store8(dst + q, _mm256_blendv_epi8(hits, fixed, known));
            continue;
        }
        if constexpr (Kind == 5 || Kind == 6) {
            // Above four unresolved lanes, do all eight queries in order.
            if (__popcnt(todo) > 4)
                todo = 255;
        }
        store8(dst + q, fixed);
        while (todo) {
            unsigned long j;
            _BitScanForward(&j, todo);
            Receiver v = {r[j], r[32 + j], r[64 + j]};
            if (Kind == 7)
                dst[q + j] = row16<true>(depth + 64 * (i + j), v);
            else if (Kind == 3 || Kind == 6)
                dst[q + j] = row16(depth + 64 * (i + j), v);
            else if (Kind == 4)
                dst[q + j] = pop32(d.rowDepth.data() + 64 * (i + j), v);
            else
                dst[q + j] = countRowTile(d.rowDepth.data() + 64 * (i + j), v);
            todo &= todo - 1;
        }
    }
}

const vector<string> methods = {"rows",        "gather",    "switch",         "narrow",     "pop",
                                "dense",       "dense16",   "hybrid",         "packet",     "direct32",
                                "directPop",   "direct16",  "packProof",      "packDirect", "blend",
                                "directBlend", "packBlend", "packDirectBlend"};
void dispatch(int method, const Data &d, short *depth, int *dst) {
    switch (method) {
    case 0:
        resolve<0>(d, depth, dst);
        break;
    case 1:
        resolve<1>(d, depth, dst);
        break;
    case 2:
        resolve<2>(d, depth, dst);
        break;
    case 3:
        resolve<3>(d, depth, dst);
        break;
    case 4:
        resolve<4>(d, depth, dst);
        break;
    case 5:
        resolve<5>(d, depth, dst);
        break;
    case 6:
        resolve<6>(d, depth, dst);
        break;
    case 7:
        packetKernel<2, true>(d, dst);
        break;
    case 8:
        packetKernel<2>(d, dst);
        break;
    case 9:
        rowKernel<true, false>(d, dst);
        break;
    case 10:
        plainPop(d, dst);
        break;
    case 11:
        plain16(d, depth, dst);
        break;
    case 12:
        convert(d.rowDepth.data(), depth, d.rowDepth.size());
        resolve<3>(d, depth, dst);
        break;
    case 13:
        convert(d.rowDepth.data(), depth, d.rowDepth.size());
        plain16(d, depth, dst);
        break;
    case 14:
        resolve<7>(d, depth, dst);
        break;
    case 15:
        plainBlend(d, depth, dst);
        break;
    case 16:
        convert(d.rowDepth.data(), depth, d.rowDepth.size());
        resolve<7>(d, depth, dst);
        break;
    case 17:
        convert(d.rowDepth.data(), depth, d.rowDepth.size());
        plainBlend(d, depth, dst);
        break;
    default:
        throw runtime_error("unknown method");
    }
}

void boundaries() {
    int taps[64];
    short words[64];
    mt19937 rng(810);
    for (int pass = 0; pass < 10000; pass++) {
        int dx = int(rng() % 5201) - 2600, dy = int(rng() % 3901) - 1950;
        const int mn = -7 * (min(0, dx) + min(0, dy));
        const int mx = 65535 - 7 * (max(0, dx) + max(0, dy));
        test(!fits({mn - 1, dx, dy}) && !fits({mx + 1, dx, dy}), "out-of-domain receiver accepted");
        Receiver r = {pass % 2 ? mn : mx, dx, dy};
        test(fits(r), "boundary rejected");
        int count = 0;
        for (int j = 0; j < 64; j++) {
            int v = r.start + r.x * (j % 8) + r.y * (j / 8);
            const int cases[] = {
                0, 32767, 32768, 65535, v, max(v - 1, 0), min(v + 1, 65535), int(rng() & 65535u)};
            taps[j] = cases[rng() % 8];
            count += taps[j] >= v;
        }
        convert(taps, words, 64);
        for (int j = 0; j < 64; j++)
            test(words[j] == taps[j] - 32768, "conversion failed");
        test(count == row16(words, r) && count == row16<true>(words, r) && count == pop32(taps, r) &&
                 count == countRowTile(taps, r),
             "boundary comparison mismatch");
    }
}

struct Fixture {
    U n, hard;
    string distribution;
};

// Preserve the physical depth and plane summary. Vary only the intercept,
// so every pattern has exactly hard/8 unresolved queries.
array<int, 9> prepare(Data &d, const Fixture &f, U seed) {
    mt19937 rng(seed);
    vector<int> active(f.n);
    for (U k = 0; k < f.n; k += 64) {
        for (U j = 0; j < 64; j++)
            active[k + j] = (j % 8) < f.hard;
        if (f.distribution == "even") {
            for (U j = 0; j < 64; j += 8)
                shuffle(active.begin() + k + j, active.begin() + k + j + 8, rng);
        } else if (f.distribution == "blocks") {
            for (U j = 0; j < 64; j++)
                active[k + j] = j < 8 * f.hard;
        } else
            shuffle(active.begin() + k, active.begin() + k + 64, rng);
    }
    for (U i = 0; i < f.n; i++) {
        auto tap = d.rowDepth.data() + 64 * i;
        int lo = INT_MAX, hi = INT_MIN;
        auto r = d.rowInputs[i];
        for (U j = 0; j < 64; j++) {
            int plane = int(j % 8) * r.x + int(j / 8) * r.y;
            int residual = tap[j] - plane;
            lo = min(lo, residual);
            hi = max(hi, residual);
        }
        test(hi > lo, "constant residual");
        for (U q = i; q < N; q += f.n) {
            int b = active[i] ? lo + 1 + int(rng() % U(hi - lo)) : ((rng() & 1) ? lo : hi + 1);
            r.start = b;
            test(fits(r), "out of range");
            d.rowInputs[q] = r;
            d.inputs[addr(q, 3)] = b;
            int count = 0;
            for (int j = 0; j < 64; j++)
                count += int64_t(tap[j]) >= int64_t(b) + int64_t(j % 8) * r.x + int64_t(j / 8) * r.y;
            d.answer[q] = count;
            int cert = proof(d, q, true);
            test((cert < 0) == bool(active[i]) && (cert < 0 || cert == count) &&
                     (active[i] == int(count > 0 && count < 64)),
                 "incorrect proof");
        }
    }
    array<int, 9> hist{};
    for (U i = 0; i < f.n; i += 8)
        hist[accumulate(active.begin() + i, active.begin() + i + 8, 0)] += N / f.n;
    return hist;
}

int main(int argc, char **argv) try {
    test(argc == 3, "run seed or check seed");
    bool check = string(argv[1]) == "check";
    test(check || string(argv[1]) == "run", "mode");
    cpuFeatures();
    int info[4];
    __cpuid(info, 1);
    test((info[2] & (1 << 23)) != 0, "POPCNT required");
    if (check)
        boundaries();
    U seed = stoul(argv[2]);
    mt19937 rng(seed);
    vector<Fixture> fixtures;
    for (U n : {2048u, N}) {
        for (U k = 0; k <= 8; k++)
            fixtures.push_back({n, k, "even"});
        for (U k : {1u, 4u, 7u})
            for (auto s : {"blocks", "mixed"})
                fixtures.push_back({n, k, s});
    }
    shuffle(fixtures.begin(), fixtures.end(), rng);
    cout << "tiles,hard,distribution,seed";
    if (check)
        cout << ",row_offset,narrow_offset,packet_offset,g0,g1,g2,g3,g4,g5,g6,g7,g8\n";
    else {
        cout << ",row_offset,narrow_offset,packet_offset,round";
        for (auto m : methods)
            cout << "," << m;
        cout << "\n";
    }
    auto prefix = [&](const Fixture &f) {
        cout << f.n << "," << f.hard << "," << f.distribution << "," << seed;
    };
    vector<int> order(methods.size());
    iota(order.begin(), order.end(), 0);
    vector<int> dst(N);
    for (auto &f : fixtures) {
        Data d(Ramp, false, f.n);
        auto hist = prepare(d, f, seed);
        vector<short> packed(d.rowDepth.size());
        for (auto v : d.rowDepth)
            test(v >= 0 && v <= 65535, "bad depth");
        convert(d.rowDepth.data(), packed.data(), packed.size());
        if (check) {
            prefix(f);
            for (auto base :
                 {uintptr_t(d.rowDepth.data()), uintptr_t(packed.data()), uintptr_t(d.depth.data())})
                cout << "," << (base % 64);
            for (int v : hist)
                cout << "," << v;
            cout << "\n";
        }
        for (int round = check ? 0 : -2; round < (check ? 1 : 9); round++) {
            shuffle(order.begin(), order.end(), rng);
            vector<double> t(methods.size());
            for (auto k : order) {
                fill(dst.begin(), dst.end(), -2);
                auto a = chrono::steady_clock::now();
                dispatch(k, d, packed.data(), dst.data());
                auto b = chrono::steady_clock::now();
                test(dst == d.answer, "incorrect filter");
                t[k] = chrono::duration<double, micro>(b - a).count();
            }
            if (!check && round >= 0) {
                prefix(f);
                for (auto base : {uintptr_t(d.rowDepth.data()), uintptr_t(packed.data()),
                                  uintptr_t(d.depth.data())})
                    cout << "," << (base % 64);
                cout << "," << round;
                for (auto v : t)
                    cout << "," << v;
                cout << "\n";
            }
        }
        for (size_t j = 0; j < packed.size(); j++)
            test(packed[j] == d.rowDepth[j] - 32768, "bad conversion");
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
