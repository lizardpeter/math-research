// Only the selector sees a packed push constant. Shading gets the plain phase.
[[vk::binding(2,0)]] RWStructuredBuffer<uint> votes;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> commands;
#include "../../rendering/directional-reuse/direction.slang"

uint2 origin(uint r) { return uint2(r&7,r>>3)*uint2(128,64); }
static const uint samplesPerRegion=1;
groupshared uint failures;
uint strip(uint r, uint unused) {
    uint key=r*8+(cfg.phase&7u)+1;
    uint seed=cfg.phase>>4;
    if(seed==0) {
        uint z=key*2654435761u;
        return (z^(z>>16))&63u;
    }
    // Avalanche the phase, region and launch seed before taking six bits.
    uint x=key^(seed*0x9e3779b9u);
    x=(x^(x>>16))*0x85ebca6bu;
    x=(x^(x>>13))*0xc2b2ae35u;
    return (x^(x>>16))&63u;
}
#include "../live-choice/probe.slang"

groupshared uint total;
[shader("compute")] [numthreads(64,1,1)]
void pick(uint lane:SV_GroupIndex) {
    if(lane==0) total=0;
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(total,votes[lane]);
    GroupMemoryBarrierWithGroupSync();
    // Tenths of a microsecond, from the earlier full-screen calibration.
    uint direct=1570u*64;
    uint corners=1395u*64+299u*(total&1023u);
#ifdef CORNER_ONLY
    uint mode=corners+100u*64<direct ? 1u : 0u;
    const uint methods=2;
#else
    uint lines=1509u*64+339u*(total>>10);
    uint margin=(cfg.phase&8u)!=0 ? 100u*64 : 0u;
    uint mode=min(corners,lines)+margin>=direct ? 0u : (corners<=lines ? 1u : 2u);
    const uint methods=3;
#endif
    if(lane==0) commands[9]=total;
    if(lane<methods) {
        commands[3*lane]=lane==0 ? 64 : 32;
        commands[3*lane+1]=lane==0 ? 64 : 128;
        commands[3*lane+2]=lane==mode ? 1 : 0;
    }
}
