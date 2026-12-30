// One writer per 8x8 tile. The ordinary and permuted maps both occupy 32 MiB.
// Route 0 is fixed, 1 rotates right by three, 2 predicts from history,
// 3 uses currently available receivers, 4 writes eight samples per strip.
struct Config { uint phase; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint2> params;
[[vk::binding(1,0)]] StructuredBuffer<int> receiver;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> meta;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> output;
[[vk::binding(4,0)]] RWStructuredBuffer<uint4> mapDepth;
static const uint N=131072, groups=N/32;
uint slot(uint q,uint r) {
    uint l=q&31;
    return (q&~31u)+(((l>>r)|(l<<(5-r)))&31);
}
uint choose(bool hard) {
    uint mask=WaveActiveBallot(hard).x;
    uint normal=countbits(mask&(mask>>1)&0x55555555u);
    uint rotated=countbits(mask&(mask>>8)&0x00ff00ffu);
    return rotated>normal?3:0;
}
uint4 noise(uint seed,uint tap) {
    uint4 n=seed+tap+uint4(0,1,2,3);
    n^=n>>7;
    return ((n*0x9e3779b9u)>>29);
}
uint4 samples(uint2 p, uint i) {
    return p.x+3*(i%8+uint4(0,1,2,3))+2*(i/8)+noise(p.y,i);
}
uint indexOf(uint tile,uint i) {
#if ROUTE==4
    return (tile&~31u)*16+(tile&31)*2+64*(i/8)+(i/4)%2;
#else
    return (tile&~31u)*16+(tile&31)+32*(i/4);
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void produce(uint3 id:SV_DispatchThreadID) {
    uint q=id.x,t=cfg.phase&7,k=t*N+q;
    uint2 p=params[k];
    uint r=0;
#if ROUTE==1
    r=3;
#elif ROUTE==2
    if(t!=0) r=meta[N+(t-1)*groups+q/32];
#elif ROUTE==3
    r=choose(uint(receiver[k]-int(p.x))<=7);
#endif
    meta[q]=(p.x<<2)|r;
    uint tile=slot(q,r);
    [loop] for(uint y=0;y<8;y++) {
        mapDepth[indexOf(tile,8*y)]=samples(p,8*y);
        mapDepth[indexOf(tile,8*y+4)]=samples(p,8*y+4);
    }
}
[shader("compute")] [numthreads(128,1,1)]
void query(uint3 id:SV_DispatchThreadID) {
    uint q=id.x&(N-1),t=cfg.phase&7,k=t*N+q;
    int ref=receiver[k]+int(cfg.phase>>4);
#if ROUTE==5
    uint2 p=params[k];
    uint code=p.x<<2;
#else
    uint code=meta[q];
#endif
    int delta=ref-int(code>>2);
#if ROUTE==2
    if((cfg.phase&8)!=0) {
        uint next=choose(uint(delta)<=7);
        if(WaveIsFirstLane()) meta[N+t*groups+q/32]=next;
    }
#endif
#if !DIRECT
    if(delta<=0 || delta>7) {
        output[id.x]=delta<=0?64:0;
        return;
    }
#endif
    uint tile=slot(q,code&3);
    int4 hits=0;
    [loop] for(uint y=0;y<8;y++) {
#if ROUTE==5
        hits+=int4(int4(noise(p.y,8*y))>=delta);
        hits+=int4(int4(noise(p.y,8*y+4))>=delta);
#else
        int4 cmp=ref+2*int(y)+int4(0,3,6,9);
        hits+=int4(int4(mapDepth[indexOf(tile,8*y)])>=cmp);
        hits+=int4(int4(mapDepth[indexOf(tile,8*y+4)])>=cmp+12);
#endif
    }
    output[id.x]=hits.x+hits.y+hits.z+hits.w;
}
