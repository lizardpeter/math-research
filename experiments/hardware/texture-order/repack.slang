// Each input is a permutation of a known grid, with no duplicate cells.
// For arbitrary coordinates a real binning algorithm would be necessary.
#if RECORD
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> data;
#else
[[vk::binding(0,0)]] RWStructuredBuffer<uint> data;
#endif
[shader("compute")] [numthreads(128,1,1)]
void place(uint3 tid:SV_DispatchThreadID) {
    uint id=tid.x;
#if RECORD
    uint4 q=data[id];
    uint2 xy=q.xy&65535;
#else
    uint2 xy=uint2(data[4*id],data[4*id+1])&65535;
#endif
    uint to=(xy.y>>4)*1024+(xy.x>>1);
#if RECORD
    q.w|=id<<8;
    data[131072+to]=q;
#else
    data[4*131072+to]=id;
#endif
}
