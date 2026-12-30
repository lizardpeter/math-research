// ALGO 0 enumerates taps, 1 uses separable prefixes, 2 uses bit planes,
// 3 maintains a packed rectangle signature and two cached weights.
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


[[vk::binding(4,0)]] RWStructuredBuffer<uint2> history;

// Return x0,y0,x1,y1 clipped to the tap grid. The rectangle is half open.
// Each center is (8*x+4, 8*y+4). Projection is (X+Z, Y-Z).
int4 projectRect(uint geom, uint motion, int t) {
    int2 p = int2(geom & 255u, (geom >> 8) & 255u)-128;
    int2 extent = int2((geom >> 16) & 255u, geom >> 24);
    int2 delta = int2(motion & 255u,(motion >> 8) & 255u)-16;
    int z = int((motion >> 16) & 255u)-16 + t*(int(motion >> 24)-4);
    p += delta*t + int2(z,-z);
    return clamp((int4(p,p+extent)+3) >> 3, 0, 8);
}

int4 prefixSum(int4 n) {
    int4 m=min(n,8-n);
    int4 p=(m*(m+1))>>1;
    return select(n<=4,p,20-p);
}
int area(int4 r) {
    int4 p=prefixSum(r);
    int2 side=max(p.zw-p.xy,0);
    return side.x*side.y;
}
uint signature(int4 r) {
    return uint(r.x | (r.y<<4) | (r.z<<8) | (r.w<<12));
}
uint rowsBefore(int y) {
    // Avoid a shift through 32 by applying two shifts of at most 16.
    uint m=4u*uint(clamp(y,0,4));
    return ((0xffffffffu<<m)<<m);
}
uint2 bits(int4 r) {
    uint column=((1u<<r.z)-(1u<<r.x))*0x01010101u;
    return column & (uint2(rowsBefore(r.y),rowsBefore(r.y-4)) ^
                     uint2(rowsBefore(r.w),rowsBefore(r.w-4)));
}
int weight(uint2 m) {
    uint2 v=countbits(m & uint2(0x00a500a5u,0xa500a500u))
        +2u*countbits(m & uint2(0x00c3a566u,0x66a5c300u))
        +4u*countbits(m & uint2(0xa55a6618u,0x18665aa5u))
        +8u*countbits(m & uint2(0x663c1800u,0x00183c66u))
        +16u*countbits(m & uint2(0x18000000u,0x00000018u));
    return int(v.x+v.y);
}
int2 totals(int4 a,int4 b) {
#if ALGO == 2
    uint2 left=bits(a),right=bits(b);
    return int2(400-weight(left|right),weight(right));
#else
    int deep=area(b);
    int both=area(int4(max(a.xy,b.xy),min(a.zw,b.zw)));
    return int2(400-area(a)-deep+both,deep);
#endif
}

// Each nonempty class must be entirely on one side of its threshold.
int resolve(int2 boundsAB, int2 w) {
    int lo=boundsAB.x, hi=boundsAB.y;
    int open=w.x, deep=w.y, shallow=400-open-deep;
    if ((open>0 && lo<0 && hi>=0) ||
        (shallow>0 && lo<168 && hi>=168) ||
        (deep>0 && lo<336 && hi>=336)) return -1;
    return (lo>=0 ? open:0)+(lo>=168 ? shallow:0)+(lo>=336 ? deep:0);
}

int directFilter(uint id,int3 receiver,int4 a,int4 b) {
    uint first=tileStart(id);
    int4 hits=0;
    int4 u=int4(0,1,2,3);
    int4 areaA=int4(u>=a.x)*int4(u<a.z);
    int4 areaB=int4(u>=b.x)*int4(u<b.z);
    int4 rightA=int4(u+4>=a.x)*int4(u+4<a.z);
    int4 rightB=int4(u+4>=b.x)*int4(u+4<b.z);
#if UNROLL
    [ForceUnroll]
#else
    [loop]
#endif
    for(int y=0;y<8;y++){
        int v=receiver.x+receiver.z*y;
        int ax=(y>=a.y && y<a.w) ? 24:0;
        int bx=(y>=b.y && y<b.w) ? 48:0;
        int4 d0=base[first+64*y]-max(ax*areaA,bx*areaB);
        int4 d1=base[first+64*y+1]-max(ax*rightA,bx*rightB);
        int4 pair=int4(d0>=v+receiver.y*u)+int4(d1>=v+receiver.y*(u+4)).wzyx;
        hits+=pair*min(y+1,8-y);
    }
    return hits.x+2*hits.y+3*hits.z+4*hits.w;
}

[shader("compute")] [numthreads(128,1,1)]
void query(uint3 t:SV_DispatchThreadID) {
    uint q=t.x,id=q&(N-1),s=slot(q,3),k=STATE+slot(id,4);
    int batch=int(q/N);
    int3 r=int3(stream[s],stream[s+32],stream[s+64]);
    int4 a=projectRect(uint(stream[k]),uint(stream[k+32]),batch);
    int4 b=projectRect(uint(stream[k+64]),uint(stream[k+96]),batch);
#if ALGO != 0
    bool valid=false;
    int2 w;
#if ALGO == 3
    uint key=signature(a)|(signature(b)<<16);
    uint2 last=uint2(0,0);
    if(batch>0) last=history[id];
    valid=batch>0 && key==last.x;
    if(valid) {
        w=int2(last.y&511u,last.y>>9);
    } else {
        w=totals(a,b);
        history[id]=uint2(key,uint(w.x|(w.y<<9)));
    }
#else
    w=totals(a,b);
#endif
    int answer=resolve(interval(id,r),w);
#if AUDIT
    result[q]=(answer+1)|(w.x<<9)|(w.y<<18)|(int(valid)<<27);
    return;
#else
    if(answer>=0) { result[q]=answer; return; }
#endif
#endif
#if !AUDIT
    result[q]=directFilter(id,r,a,b);
#endif
}
