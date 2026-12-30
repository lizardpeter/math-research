#include "../lighting.slang"

// One lane owns one sample and is the only writer of its history and output.
// Helpers receive coordinates and return their sums using subgroup shuffles.
float3 shareSum(float3 value, uint lane) {
    float3 pair = value + WaveReadLaneAt(value,lane^1u);
    return (pair + WaveReadLaneAt(pair,lane^2u))*0.25f;
}

[shader("compute")] [numthreads(128,1,1)]
void assist(uint3 tid:SV_DispatchThreadID) {
    uint i = tid.x, t = cfg.bits&7, j = t*P+i;
    uint2 item = surface[j];
    uint mask = (item.y>>24)&15;
    int2 p = coords(item.x);
    bool valid = t!=0 && (cfg.bits&16)==0 && (item.y>>31)==0;
    valid = valid && (((item.y^surface[max(j,P)-P].y)>>24)&15)==0;
    uint4 anchor = 0;
    if(valid) anchor = history[i];
    int2 d = valid ? p-coords(anchor.x) : int2(0);
    bool hard = !valid || d.x*d.x+d.y*d.y>12100;
    uint lane = WaveGetLaneIndex();
    uint jobs = WaveActiveBallot(hard).x;
    uint n = countbits(jobs);
    uint rank = WavePrefixCountBits(hard);
    bool eligible = WaveGetLaneCount()==32 && n>0 && n<=8;
    Field f = (Field)0;
    if(eligible) {
        uint team = lane>>2;
        uint remaining = jobs;
        [ForceUnroll] for(uint a=0; a<7; a++)
            if(a<team) remaining &= remaining-1;
        // Extra teams read an active lane and discard their result.
        uint first = firstbitlow(remaining==0 ? jobs : remaining);
        int2 source = WaveReadLaneAt(p,first);
        uint visibility = WaveReadLaneAt(mask,first);
        uint group = lane&3;
        if((visibility & (1u<<group))!=0)
            f = evaluate(float2(source)/4096.0f,t*LIGHTS+group*K,true);
        uint resultLane = min(rank,7u)*4;
        f.value = WaveReadLaneAt(shareSum(f.value,lane),resultLane);
        f.dx = WaveReadLaneAt(shareSum(f.dx,lane),resultLane);
        f.dy = WaveReadLaneAt(shareSum(f.dy,lane),resultLane);
    } else if(hard) {
        f = allLights(float2(p)/4096.0f,t,mask,true);
    }
    if(hard) history[i] = uint4(item.x,packField(f));
    else f.value = predict(anchor.yzw,float2(d)/4096.0f);
    bool layoutOK = WaveGetLaneCount()==32 && lane==(i&31);
    finishSample(j,item.y,f.value,layoutOK ? (hard ? 15u : 0u) : 255u);
}
