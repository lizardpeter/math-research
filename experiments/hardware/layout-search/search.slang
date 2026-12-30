// WIDTH taps of one tile are consecutive in memory. LOAD is the vector
// width in the declaration, ACC is the number of partial hit counts.
// ROWS rows are expanded per loop iteration. No change in comparison math.
struct Config { uint mask; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(2,0)]] StructuredBuffer<int> bounds;
[[vk::binding(3,0)]] RWStructuredBuffer<int> results;
#if LOAD == 1
#define ITEM int
#elif LOAD == 2
#define ITEM int2
#elif LOAD == 4
#define ITEM int4
#else
#error Unsupported load size
#endif
[[vk::binding(4,0)]] StructuredBuffer<ITEM> packedDepth;

uint address(uint q, uint fields) {
    return (q & ~31u) * fields + (q & 31u);
}

int classify(uint tile, int3 r) {
    uint b = address(tile, 4);
    int sx = bounds[b+64] - 7*r.y;
    int sy = bounds[b+96] - 7*r.z;
    int low = bounds[b] - 7*r.x + 7*(min(0,sx)+min(0,sy));
    int high = bounds[b+32] - 7*r.x + 7*(max(0,sx)+max(0,sy));
    return low >= 0 ? 64 : high < 0 ? 0 : -1;
}

[shader("compute")] [numthreads(GROUP,1,1)]
void candidate(uint3 tid:SV_DispatchThreadID) {
    uint q = tid.x, tile = q & cfg.mask;
    uint a = address(q, 3);
    int3 r = int3(receivers[a], receivers[a+32], receivers[a+64]);
#if PROOF
    int answer = classify(tile, r);
    if (answer >= 0) {
        results[q] = answer;
        return;
    }
#endif
    uint base = (tile & ~31u)*64 + (tile & 31u)*WIDTH;
    int4 hits = 0;
#if ROWS == 8
    [ForceUnroll]
#else
    [loop]
#endif
    for (int y0 = 0; y0 < 8; y0 += ROWS) {
        [ForceUnroll] for (int j=0; j<ROWS; ++j) {
            int y = y0+j;
            int start = r.x + y*r.z;
            [ForceUnroll] for (int x=0; x<8; x+=LOAD) {
                uint offset = base + y*256 + 32*(x/WIDTH)*WIDTH + (x%WIDTH);
                ITEM taps = packedDepth[offset/LOAD];
                [ForceUnroll] for (int k=0; k<LOAD; ++k) {
#if LOAD == 1
                    int tap = taps;
#else
                    int tap = taps[k];
#endif
                    hits[(x+k)%ACC] += int(tap >= start + (x+k)*r.y);
                }
            }
        }
    }
    results[q] = hits.x + hits.y + hits.z + hits.w;
}
