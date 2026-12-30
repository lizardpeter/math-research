#include "../relative.slang"

// Cache one ordered partial sum of 0 to 4 light groups. The remaining
// groups are appended every frame in exactly their direct evaluation order.
[shader("compute")] [numthreads(128,1,1)]
void prefixShade(uint3 tid:SV_DispatchThreadID) {
    uint i=tid.x, t=cfg.bits&7, j=t*P+i;
    uint2 current=surface[j], prior=surface[max(j,P)-P];
    int2 xy=coords(current.x);
    uint visible=(current.y>>24)&15;
    bool valid=t>0 && (current.y>>31)==0;
    uint selected=PREFIX;
    uint stable=0;
    if(valid) {
        uint dirty=(report[t*8] | ((current.y^prior.y)>>24))&15;
        int2 shift=xy-coords(prior.x);
        [ForceUnroll] for(uint k=0;k<4;k++) {
            uint a=t*64+k*16;
            if(any(point(a)-point(max(a,64u)-64)!=shift)) dirty |= 1u<<k;
        }
        stable=firstbitlow(dirty|16u);
    }
#if PREFIX == 0
    selected=valid ? stable : 4u;
#endif
    uint4 h=0;
    if(valid && selected>0 && selected<=stable) h=history[i];
    bool hit=selected!=0 && h.x==selected;
    float3 sum=hit?asfloat(h.yzw):float3(0);
    uint begin=hit?selected:0u;
    [loop] for(uint k=begin;k<4;k++) {
        if((visible&(1u<<k))!=0)
            sum+=evaluate(float2(xy)/4096.0f,t*64+k*16,false).value;
        if(k+1==selected) history[i]=uint4(selected,asuint(sum));
    }
    if(selected==0) history[i]=uint4(0);
    finishSample(j,current.y,0.25f*sum,15u & (15u<<begin));
}
