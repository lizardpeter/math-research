// Reuse the exact blocker search and hardware comparison filter.
#define MODE 0
#include "../continuous-shadows/penumbra.slang"

[[vk::binding(4,0)]] RWStructuredBuffer<uint> scratch;
static const uint BINS = 4096;
static const uint TICKETS = BINS;
static const uint IDS = BINS + 1048576;

#if KEY == 7
static const uint DECISION = IDS + 1048576;
struct Params { uint count; };
[[vk::push_constant]] ConstantBuffer<Params> settings;
groupshared uint brokenPairs, brokenRuns;

int2 location(uint i)
{
    uint xy=receivers[i].x;
    return int2(xy&65535,xy>>16);
}

// One sample per stratum. Only power-of-two input lengths are used here.
[shader("compute")] [numthreads(256,1,1)]
void chooseOrder(uint j : SV_GroupIndex)
{
    if (j==0) { brokenPairs=0; brokenRuns=0; }
    GroupMemoryBarrierWithGroupSync();
    uint n=settings.count;
    uint step=n>>8;
    uint base=j*step + (((j*811+17)&((step>>5)-1))<<5);
    uint i=base+(j*13+(j>>4)+11)%31;
    int2 here=location(i);
    if (any(abs(here-location(i+1))>32)) InterlockedAdd(brokenPairs,1);
    if (any(abs(here-location((i+128)&(n-1)))>int2(384,64))) InterlockedAdd(brokenRuns,1);
    GroupMemoryBarrierWithGroupSync();
    if (j==0) {
        scratch[DECISION]=(brokenPairs>=16 ? 5 : (brokenRuns>=96 ? 7 : 0));
        scratch[DECISION+1]=brokenPairs;
        scratch[DECISION+2]=brokenRuns;
    }
}
#endif

uint keyFor(uint4 q)
{
    uint x=q.x&65535, y=q.x>>16;
    uint expensive=uint(asfloat(q.w)>=0.09f);
#if KEY == 7
    uint shift=scratch[DECISION];
    return (x>>shift)+((y>>shift)<<(11-shift));
#elif KEY == 1
    return (x>>10)+2*(y>>10);
#elif KEY == 2
    return expensive;
#elif KEY == 3
    return (x>>7)+16*(y>>7);
#elif KEY == 4
    return (x>>6)+32*(y>>6);
#elif KEY == 5
    return (x>>5)+64*(y>>5);
#else
    return 2*((x>>6)+32*(y>>6))+expensive;
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void countKeys(uint3 tid : SV_DispatchThreadID)
{
#if KEY == 7
    if (scratch[DECISION]==0) return;
#endif
    uint i=tid.x;
    uint ticket;
    InterlockedAdd(scratch[keyFor(receivers[i])],1,ticket);
    scratch[TICKETS+i]=ticket;
}

groupshared uint work[256];
[shader("compute")] [numthreads(256,1,1)]
void scanKeys(uint j : SV_GroupIndex)
{
#if KEY == 7
    if (scratch[DECISION]==0) return;
#endif
    uint sum=0;
    [ForceUnroll] for(uint k=0;k<16;++k) {
        uint index=16*j+k;
        uint count=scratch[index];
        scratch[index]=sum;
        sum+=count;
    }
    work[j]=sum;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for(uint width=1;width<256;width*=2) {
        uint value=work[j]+(j>=width ? work[max(j,width)-width] : 0u);
        GroupMemoryBarrierWithGroupSync();
        work[j]=value;
        GroupMemoryBarrierWithGroupSync();
    }
    uint offset=work[j]-sum;
    [ForceUnroll] for(uint k=0;k<16;++k)
        scratch[16*j+k]+=offset;
}

[shader("compute")] [numthreads(128,1,1)]
void writeIDs(uint3 tid : SV_DispatchThreadID)
{
#if KEY == 7
    if (scratch[DECISION]==0) return;
#endif
    uint i=tid.x;
    uint index=scratch[keyFor(receivers[i])]+scratch[TICKETS+i];
    scratch[IDS+index]=i;
}

[shader("compute")] [numthreads(128,1,1)]
void shadeIDs(uint3 tid : SV_DispatchThreadID)
{
#if KEY == 7
    uint original=tid.x;
    [branch] if (scratch[DECISION]!=0) original=scratch[IDS+tid.x];
#else
    uint original=scratch[IDS+tid.x];
#endif
    visibility[original]=shade(receivers[original]);
}
