// Two words per phase. Never read a future phase. The route pass zeroes
// its counter and the corner shader may increment it afterwards.
[[vk::binding(4,0)]] RWStructuredBuffer<uint> state;
#include "../probe-cost/decision.slang"

[shader("compute")] [numthreads(64,1,1)]
void route(uint lane:SV_GroupIndex) {
    uint p=cfg.phase&7;
    // 0 = unconditional probe, 1 = use feedback only,
    // 2 = previous direct path issued an indirect probe this frame.
    uint policy=cfg.phase>>3;
    bool wasDirect=false;
    if(policy!=0) wasDirect=state[2*p-2]==0;
    bool fresh=policy==0 || (policy==2 && wasDirect);
    if(lane==0) total=0;
    GroupMemoryBarrierWithGroupSync();
    if(fresh) InterlockedAdd(total,votes[lane]);
    GroupMemoryBarrierWithGroupSync();
    if(lane!=0) return;
    uint cost=total*64;
    if(!fresh) cost=wasDirect ? 12288u : state[2*p-1];
    uint mode=299u*cost<75u*4096u ? 1u : 0u;
    state[2*p]=mode;
    state[2*p+1]=0;
    commands[0]=64; commands[1]=64; commands[2]=1-mode;
    commands[3]=32; commands[4]=128; commands[5]=mode;
    commands[6]=64; commands[7]=1; commands[8]=1-mode;
    commands[9]=cost;
    commands[10]=fresh ? 1u : 0u;
}
