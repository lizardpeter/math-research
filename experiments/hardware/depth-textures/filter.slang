// K adjacent PCF samples span K+1 texels on each axis. The returned
// numerator has denominator 256*K*K. Atlas quadrants have disjoint borders.
#ifndef SHADOW_FRAME
[[vk::binding(0,0)]] StructuredBuffer<uint4> queries;
[[vk::binding(3,0)]] RWStructuredBuffer<float> output;
#endif
[[vk::binding(1,0)]] RWStructuredBuffer<float2> blocks;
[[vk::binding(2,0)]] RWStructuredBuffer<float2> expanded;
[[vk::binding(0,1)]] Texture2D<float> depth;
[[vk::binding(1,1)]] SamplerComparisonState compareDepth;
[[vk::binding(2,1)]] SamplerState regular;
static const float pixel=1.0/2048;
static const int pairs=(K+1)/2;

uint slot(int2 p) {return uint(p.x+256*p.y);}
float2 joinBounds(float2 a, float2 b) {return float2(min(a.x,b.x),max(a.y,b.y));}
float2 cover(int2 a,int2 b) {
    return joinBounds(joinBounds(blocks[slot(a)],blocks[slot(b)]),
                      joinBounds(blocks[slot(int2(b.x,a.y))],blocks[slot(int2(a.x,b.y))]));
}

[shader("compute")] [numthreads(128,1,1)]
void build(uint3 tid:SV_DispatchThreadID) {
    int2 p=int2(tid.x&255,tid.x>>8)*8;
    float4 lo=1,hi=0;
    [ForceUnroll] for(int j=0;j<4;j++)
        [ForceUnroll] for(int i=0;i<4;i++){
            float4 d=depth.GatherRed(regular,float2(p+int2(i,j)*2+1)*pixel);
            lo=min(lo,d);
            hi=max(hi,d);
        }
    blocks[tid.x]=float2(min(min(lo.x,lo.y),min(lo.z,lo.w)),
                         max(max(hi.x,hi.y),max(hi.z,hi.w)));
}

[shader("compute")] [numthreads(128,1,1)]
void extend(uint3 tid:SV_DispatchThreadID) {
    int2 a=int2(tid.x&255,tid.x>>8);
    expanded[tid.x]=cover(a,min(a+1,a|127));
}

struct Region {
    int2 start,lo,hi,phase;
    float z;
};

float weight(int i,int phase) {
    return i==0 ? float(16-phase) : (i==K ? float(phase) : 16.0);
}

float sampleAt(Region r,float2 location){
    float2 p=clamp(location,float2(r.lo),float2(r.hi));
    return depth.SampleCmpLevelZero(compareDepth,(p+0.5)*pixel,r.z);
}

// Merge both weights onto the correct texel when an edge pair collapses.
float2 pairWeights(int i,int phase,int anchor,int lo,int hi){
    float2 w=float2(weight(i,phase),weight(i+1,phase));
    return anchor<lo ? float2(w.x+w.y,0) :
          (anchor>=hi ? float2(0,w.x+w.y) : w);
}
float quad(Region r,int2 offset) {
    int2 p=r.start+offset;
    float2 a=pairWeights(offset.x,r.phase.x,p.x,r.lo.x,r.hi.x);
    float2 b=pairWeights(offset.y,r.phase.y,p.y,r.lo.y,r.hi.y);
    float2 uv=float2(clamp(p,r.lo,r.hi-1)+1)*pixel;
    float4 seen=depth.GatherCmpRed(compareDepth,uv,r.z).wzxy;
    return dot(seen,a.xyxy*b.xxyy);
}

// With phases near (2/3,4/5), the four binary results receive weights
// close to (1,2,4,8)/15. Recover the four bits from one filtered scalar.
float codedQuad(Region r,int2 offset) {
    float2 at=float2(r.start+offset)+float2(171,205)*(1.0/256);
    uint mask=uint(round(15*sampleAt(r,at)));
    float4 bits=float4((mask >> uint4(0,1,2,3)) & 1);
    float2 a=float2(weight(offset.x,r.phase.x),weight(offset.x+1,r.phase.x));
    float2 b=float2(weight(offset.y,r.phase.y),weight(offset.y+1,r.phase.y));
    return dot(bits,a.xyxy*b.xxyy);
}

float solve(Region r){
    float result=0;
#if PATH == 0
    [ForceUnroll] for(int j=0;j<K;j++)
        [ForceUnroll] for(int i=0;i<K;i++)
            result+=sampleAt(r,float2(r.start+int2(i,j))+float2(r.phase)*(1.0/16))*256.0;
#elif PATH == 1
    [ForceUnroll] for(int j=0;j<=K;j++)
        [ForceUnroll] for(int i=0;i<=K;i++){
            int2 p=clamp(r.start+int2(i,j),r.lo,r.hi);
            float d=depth.Load(int3(p,0));
            result+=(d>=r.z ? weight(i,r.phase.x)*weight(j,r.phase.y) : 0.0);
        }
#elif PATH == 2
    [ForceUnroll] for(int j=0;j<pairs;j++)
        [ForceUnroll] for(int i=0;i<pairs;i++)
            result+=quad(r,int2(2*i,2*j));
#elif PATH == 6
    [ForceUnroll] for(int j=0;j<pairs;j++)
        [ForceUnroll] for(int i=0;i<pairs;i++)
            result+=codedQuad(r,int2(2*i,2*j));
#elif PATH == 3
    // Pair the equal-weight interior. Both ends use a texel center.
    [ForceUnroll] for(int j=0;j<=pairs;j++)
        [ForceUnroll] for(int i=0;i<=pairs;i++){
            float2 p=float2(i==0 ? 0.0 : (i==pairs ? float(K) : 2*i-0.5),
                            j==0 ? 0.0 : (j==pairs ? float(K) : 2*j-0.5));
            float a=i==0 ? 16-r.phase.x : (i==pairs ? r.phase.x : 32);
            float b=j==0 ? 16-r.phase.y : (j==pairs ? r.phase.y : 32);
            result+=sampleAt(r,float2(r.start)+p)*(a*b);
        }
#else
    // Each paired endpoint needs a rational phase. PATH 4 keeps the four
    // corners exact and snaps a single fractional axis to the 16-unit grid.
    [ForceUnroll] for(int j=0;j<pairs;j++)
        [ForceUnroll] for(int i=0;i<pairs;i++){
            bool edgeX=i==0 || i==pairs-1;
            bool edgeY=j==0 || j==pairs-1;
#if PATH == 4 || PATH == 7
            if(edgeX && edgeY) {
#if PATH == 4
                result+=quad(r,int2(2*i,2*j));
#else
                result+=codedQuad(r,int2(2*i,2*j));
#endif
                continue;
            }
#endif
            float2 right=float2(weight(2*i+1,r.phase.x),weight(2*j+1,r.phase.y));
            float2 scale=right+float2(weight(2*i,r.phase.x),weight(2*j,r.phase.y));
            float2 p=float2(r.start+int2(2*i,2*j))+right/scale;
            float v=sampleAt(r,p)*(scale.x*scale.y);
#if PATH == 4 || PATH == 7
            if(edgeX || edgeY) v=round(v*(1.0/16))*16;
#endif
            result+=v;
        }
#endif
    return result;
}

#ifndef SHADOW_FRAME
[shader("compute")] [numthreads(128,1,1)]
void filterDepth(uint3 tid:SV_DispatchThreadID){
#ifndef REPACK
#define REPACK 0
#endif
#if REPACK == 1
    // The second query range is in image order. The top bits name the caller.
    uint4 q=queries[131072+tid.x];
    tid.x=q.w>>8;
#elif REPACK == 2
    // Just four bytes per query for this index. The records stay in place.
    tid.x=queries[131072+(tid.x>>2)][tid.x&3];
    uint4 q=queries[tid.x];
#else
    uint4 q=queries[tid.x];
#endif
    int2 center=int2(q.xy&65535);
    int2 slope=int2(q.xy)>>16;
    int bias=max(abs(slope.x),abs(slope.y));
    Region r;
    r.lo=center & ~1023;
    r.hi=r.lo+1023;
    r.start=center-(K-1)/2;
    r.phase=int2(q.w&15,(q.w>>4)&15);
    r.z=float(clamp(int(q.z)-bias,0,65536))*(1.0/65536);
#if PROOF != 0
    int2 a=max(r.start,r.lo)>>3;
#if PROOF == 1 || PROOF == 3
    float2 limits=cover(a,min(r.start+K,r.hi)>>3);
#else
    float2 limits=expanded[slot(a)];
#endif
    bool pass=r.z<=limits.x;
    bool fail=r.z>limits.y;
#if PROOF >= 3
    output[tid.x]=pass ? 1.0 : (fail ? 0.0 : 2.0);
    return;
#else
    [branch] if(pass || fail){
        output[tid.x]=pass ? float(K*K*256) : 0.0;
        return;
    }
#endif
#endif
#if PROOF < 3
    output[tid.x]=solve(r);
#endif
}
#endif
