#include "scene.slang"
#define SHADOW_FRAME 1
#include "../../hardware/depth-textures/filter.slang"
[[vk::binding(0,0)]] RWStructuredBuffer<float2> zPairs;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> image;

[shader("compute")] [numthreads(128,1,1)]
void raster(uint3 tid:SV_DispatchThreadID) {
    uint q=tid.x;
#if PRODUCER!=0
    // One 8x8 tile per 32-lane subgroup. Each lane writes two neighbors.
    uint tile=q>>5;
    uint2 xy=uint2(tile&255,tile>>8)*8+uint2((q&3)*2,(q>>2)&7);
#else
    uint2 xy=uint2((q&1023)*2,q>>10);
#endif
    int2 p=int2(xy);
    int scene=int(cfg.phase>>3),t=int(cfg.phase&7);
    int z=ground(p);
    float2 pair=float2(z-heightAt(p,scene,t),z+3-heightAt(p+int2(1,0),scene,t))*(1.0/65536);
    zPairs[xy.y*1024+xy.x/2]=pair;
#if PRODUCER==2
    float lo=WaveActiveMin(min(pair.x,pair.y));
    float hi=WaveActiveMax(max(pair.x,pair.y));
    if(WaveIsFirstLane()) blocks[tile]=float2(lo,hi);
#endif
}

// This map is a single field. Internal 1024 boundaries are traversable.
[shader("compute")] [numthreads(128,1,1)]
void widen(uint3 tid:SV_DispatchThreadID) {
    int2 a=int2(tid.x&255,tid.x>>8);
    expanded[tid.x]=cover(a,min(a+1,255));
}

// The camera contract keeps the complete footprint within the texture.
// Eliminate per-pair clamps on all methods using this specialization.
float interior(Region r) {
    float sum=0;
    [ForceUnroll] for(int j=0;j<8;j+=2) {
        float2 wy=float2(weight(j,r.phase.y),weight(j+1,r.phase.y));
        [ForceUnroll] for(int i=0;i<8;i+=2) {
            float2 wx=float2(weight(i,r.phase.x),weight(i+1,r.phase.x));
            float2 uv=float2(r.start+int2(i+1,j+1))*pixel;
            float4 taps=depth.GatherCmpRed(compareDepth,uv,r.z).wzxy;
            sum+=dot(taps,wx.xyxy*wy.xxyy);
        }
    }
    return sum;
}

[shader("compute")] [numthreads(128,1,1)]
void screen(uint3 tid:SV_DispatchThreadID) {
    int q=int(tid.x);
#if TILED
    int2 xy=int2(((q>>7)&63)*16+(q&15),(q>>13)*8+((q>>4)&7));
#else
    int2 xy=int2(q&1023,q>>10);
#endif
    int2 uv=camera(xy,int(cfg.phase>>3),int(cfg.phase&7));
    Region r;
    r.start=(uv>>4)-3;
    r.phase=uv&15;
    r.lo=int2(0);
    r.hi=int2(2047);
    int ref=24576+((3*uv.x+2*uv.y)>>4)-64;
#ifdef TERRACES
    ref-=terrace(uv>>4,int(cfg.phase>>3));
#endif
    r.z=float(ref)*(1.0/65536);
    uint result=0;
    uint route=2;
#if PROOF!=0
    int2 a=r.start>>3;
#if PROOF==1
    float2 range=cover(a,(r.start+7)>>3);
#else
    float2 range=expanded[slot(a)];
#endif
    route=r.z<=range.x ? 1u : (r.z>range.y ? 0u : 2u);
    [branch] if(route!=2) result=route*12544;
    else
#endif
    {
#if PATH==8
        result=uint(interior(r));
#else
        result=uint(solve(r));
#endif
    }
    uint index=uint(xy.x+1024*xy.y);
#if DIAGNOSTIC
    image[index]=result|(route<<16);
#else
    image[index]=shade(uv,result);
#endif
}
