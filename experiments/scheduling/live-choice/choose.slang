// A 1024x512 image has 64 regions of 128x64 pixels. Each region holds
// 64 strips of 32x4 pixels. No geometry or result from a future phase is read.
[[vk::binding(2,0)]] RWStructuredBuffer<uint> votes;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> commands;
uint2 origin(uint r) { return uint2(r&7,r>>3)*uint2(128,64); }
#if AREA
#define REGION_ROUTING 1
uint2 regionStart(uint route,uint slot) {
    return origin(commands[256+16+64*route+slot]);
}
#endif
#include "../../rendering/directional-reuse/direction.slang"

groupshared uint failures;
static const uint samplesPerRegion = AREA!=0 ? 4 : 1;
uint strip(uint r, uint sampleIndex) {
    uint z=(r*8+cfg.phase+1)*2654435761u;
    return ((z^(z>>16))+17*sampleIndex)&63u;
}

#include "probe.slang"

// Scores in arbitrary common units. A strip contains three corner fallback
// groups or two line fallback groups. The geometric decisions remain local.
uint best(uint vote, uint n) {
    uint direct=270*n;
    uint corners=162*n+68*(vote&1023u);
    uint lines=220*n+75*(vote>>10);
    return min(corners,lines)>=direct ? 0u : (corners<=lines ? 1u : 2u);
}
groupshared uint population[3];
groupshared uint total;
[shader("compute")] [numthreads(64,1,1)]
void pick(uint lane:SV_GroupIndex) {
#if AREA
    if(lane<3) population[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint v=0;
    [unroll] for(uint i=0;i<4;++i) v+=votes[lane*4+i];
    uint mode=best(v,4), slot;
    InterlockedAdd(population[mode],1u,slot);
    commands[256+16+mode*64+slot]=lane;
    GroupMemoryBarrierWithGroupSync();
    if(lane<3) {
        commands[256+3*lane]=lane==0 ? 8 : 4;
        commands[257+3*lane]=lane==0 ? 8 : 16;
        commands[258+3*lane]=population[lane];
    }
#else
    if(lane==0) total=0;
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(total,votes[lane]);
    GroupMemoryBarrierWithGroupSync();
    if(lane<3) {
        commands[3*lane]=lane==0 ? 64 : 32;
        commands[1+3*lane]=lane==0 ? 64 : 128;
        commands[2+3*lane]=lane==best(total,64) ? 1 : 0;
    }
#endif
}
