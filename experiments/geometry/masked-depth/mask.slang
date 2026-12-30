// Query-only variant. The depth map need never be written.
// MODE 0 uses whole tiles, 1 a moving diagonal, 2 a supplied bit mask.
// ALGO 0 direct, 1 union interval, 2 disjoint intervals with exact counts.
// In audit builds, store the classification or -1 instead of the full result.
[[vk::binding(0,0)]] StructuredBuffer<int4> base;
[[vk::binding(1,0)]] StructuredBuffer<int> stream;
[[vk::binding(2,0)]] RWStructuredBuffer<int> bounds;
[[vk::binding(3,0)]] RWStructuredBuffer<int> result;
static const uint N=131072, STATE=24*N;

uint slot(uint id,uint k) { return (id & ~31u)*k+(id&31u); }
uint tileStart(uint id) { return (id & ~31u)*16+(id&31u)*2; }

[shader("compute")] [numthreads(128,1,1)]
void build(uint3 t:SV_DispatchThreadID) {
    uint id=t.x,a=tileStart(id);
    int dx=base[a+1].w-base[a].x, dy=base[a+7*64].x-base[a].x;
    int lo=0x7fffffff,hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll] for(int j=0;j<2;j++){
            int4 e=7*base[a+64*y+j]-dx*(4*j+int4(0,1,2,3))-dy*y;
            [ForceUnroll] for(int k=0;k<4;k++){
                lo=min(lo,e[k]); hi=max(hi,e[k]);
            }
        }
    }
    uint b=slot(id,4);
    bounds[b]=lo; bounds[b+32]=hi;
    bounds[b+64]=dx; bounds[b+96]=dy;
}

int2 interval(uint id,int3 r){
    uint b=slot(id,4);
    int dx=bounds[b+64]-7*r.y,dy=bounds[b+96]-7*r.z;
    return int2(bounds[b]-7*r.x+7*(min(dx,0)+min(dy,0)),
                bounds[b+32]-7*r.x+7*(max(dx,0)+max(dy,0)));
}

int area(uint q) {
#if MODE == 0
    return 64*stream[STATE+q];
#elif MODE == 1
    // x+y<k. Reflect the complementary triangle when k exceeds eight.
    int k=stream[STATE+q], n=min(k,15-k);
    int triangle=n*(n+1)/2;
    return k<=7 ? triangle : 64-triangle;
#else
    return int(countbits(uint(stream[STATE+q]))+countbits(uint(stream[STATE+8*N+q])));
#endif
}

int decide(int2 range,int covered) {
    int low=range.x,high=range.y;
    // A single conservative interval over the entire footprint.
    if(low >= (covered>0?7*26:0)) return 64;
    if(high < (covered==64?7*24:0)) return 0;
#if ALGO == 2
    // Two disjoint classes. Outside the mask every test passes. Inside
    // the mask every depth drops by at least 24, so every test fails.
    if(low>=0 && high<7*24) return 64-covered;
#endif
    return -1;
}

int4 active(uint q,int4 x,int y){
#if MODE == 0
    return int4(stream[STATE+q]);
#elif MODE == 1
    return int4(x+y<stream[STATE+q]);
#else
    uint word=uint(stream[STATE+q+uint(y/4)*8*N]);
    return int4((uint4(word) >> uint4(8*(y%4)+x)) & 1u);
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void query(uint3 t:SV_DispatchThreadID) {
    uint q=t.x,id=q&(N-1),b=slot(q,3);
    int3 r=int3(stream[b],stream[b+32],stream[b+64]);
#if ALGO != 0
    int answer=decide(interval(id,r),area(q));
#if AUDIT
    result[q]=answer;
    return;
#else
    if(answer>=0){result[q]=answer;return;}
#endif
#endif
#if !AUDIT
    uint a=tileStart(id);
    int4 hits=0;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll] for(int j=0;j<2;j++){
            int4 x=int4(0,1,2,3)+4*j;
            int4 dz=active(q,x,y)*(24+(x&1)+(y&1));
            int4 v=base[a+y*64+j]-dz;
            hits+=int4(v>=r.x+x*r.y+y*r.z);
        }
    }
    result[q]=hits.x+hits.y+hits.z+hits.w;
#endif
}
