// All five storage orders in this family use one bound pipeline.
// Only a push constant and the corresponding depth view vary.
struct Config { uint shift; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(2,0)]] StructuredBuffer<int> bounds;
[[vk::binding(3,0)]] RWStructuredBuffer<int> results;
#ifdef FOUR
[[vk::binding(4,0)]] StructuredBuffer<int4> taps;
#else
[[vk::binding(4,0)]] StructuredBuffer<int> taps;
#endif

[shader("compute")] [numthreads(128,1,1)]
void visit(uint3 id:SV_DispatchThreadID) {
    uint q=id.x, block=q&~31u, lane=q&31u;
    uint a=block*3+lane;
    int3 r=int3(receivers[a],receivers[a+32],receivers[a+64]);
#if PROOF
    uint b=block*4+lane;
    int sx=bounds[b+64]-7*r.y,sy=bounds[b+96]-7*r.z;
    int low=bounds[b]-7*r.x+7*(min(0,sx)+min(0,sy));
    int high=bounds[b+32]-7*r.x+7*(max(0,sx)+max(0,sy));
    if(low>=0 || high<0) {
        results[q]=low>=0 ? 64 : 0;
        return;
    }
#endif
    uint s=cfg.shift;
    uint slot=((lane>>s)|(lane<<(5u-s)))&31u;
#ifdef FOUR
    uint base=block*16+slot;
    int4 hits=0;
    [loop] for(int j=0;j<8;j++) {
        int4 ref=r.x+j*r.z+int4(0,1,2,3)*r.y;
        hits+=int4(taps[base+64*j]>=ref);
        hits+=int4(taps[base+64*j+32]>=ref+4*r.y);
    }
    results[q]=hits.x+hits.y+hits.z+hits.w;
#else
    uint base=block*64+slot;
    int hits=0;
    [loop] for(int j=0;j<8;j++) {
        [ForceUnroll] for(int i=0;i<8;i++)
            hits+=int(taps[base+32*(8*j+i)]>=r.x+i*r.y+j*r.z);
    }
    results[q]=hits;
#endif
}
