// Current frame only. Input has an orthographic height (Q16) and packed
// normal + reflectance. The output alpha magnitude records the moving lobe.
// Its sign records the sharing decision, including negative zero.
struct Phase { uint phase; };
[[vk::push_constant]] ConstantBuffer<Phase> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint2> surface;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> image;
static const uint width = 1024;
static const float3 colors[4] = {
    float3(1,.25,.125), float3(.125,1,.25),
    float3(.25,.125,1), float3(.75,.875,1)
};

#ifdef FACTORED
#include "../../approximation/panel-algebra/weights.slang"

// Interpolation needs the incident vector before projection.
float3 panel(float3 p, uint i) {
    float3 d=float3(float(i&3)-1.5, i<4 ? -.625 : .625, 3.5+.25*(i&3))-p;
    float4 q=edgeWeights(d);
    float u=.4*(q.w-q.y), v=q.x-q.z;
    float sum=(q.x+q.z)+(q.y+q.w);
    return float3(u*d.z,v*d.z,.2*sum-u*d.x-v*d.y)*3.141592653589793;
}
float3 directLight(float3 p,float3 n) {
    float3 answer=0;
    [unroll] for(uint i=0;i<LIGHTS;++i) {
        float3 d=float3(float(i&3)-1.5, i<4 ? -.625 : .625, 3.5+.25*(i&3))-p;
        answer+=colors[i&3]*projected(d,n,edgeWeights(d));
    }
    return answer*3.141592653589793;
}
#else
float3 edge(float3 a, float3 b) {
    float z=1-dot(a,b);
    float k=mad(mad(mad(0.010194059f,z,0.021132188f),z,0.053053882f),z,0.15915494f);
    return cross(a,b)*k;
}
float3 panel(float3 p, uint i) {
    float3 d=float3(float(i&3)-1.5, i<4 ? -.625 : .625, 3.5+.25*(i&3))-p;
    float3 a=normalize(d+float3(-.5,-.2,0));
    float3 b=normalize(d+float3( .5,-.2,0));
    float3 c=normalize(d+float3( .5, .2,0));
    float3 f=normalize(d+float3(-.5, .2,0));
    return (edge(a,b)+edge(b,c)+edge(c,f)+edge(f,a))*3.141592653589793;
}
float3 directLight(float3 p, float3 n) {
    float3 answer=0;
#if EXPAND
    [unroll]
#else
    [loop]
#endif
    for(uint i=0;i<LIGHTS;++i) answer+=colors[i&3]*dot(n,panel(p,i));
    return answer;
}
#endif
float3 point(uint2 px, uint h) {
    return float3((float2(px)+.5-float2(512,256))/256.0,float(h)/65536.0);
}
float3 normalAt(uint data) {
    return normalize(float3((float2(data&255,(data>>8)&255)-127.5)*(.18/127.5),1));
}
void finish(uint k, float3 p, float3 n, uint data, float3 diffuse, bool reused) {
    float3 axis=normalize(float3(-p.x+.375*(int(cfg.phase)-3),.25-p.y,4.5-p.z));
    float s=saturate(dot(axis,n));
    [unroll] for(int j=0;j<8;j++) s*=s;
    float gloss=.25*s;
    float albedo=.25+.75*float((data>>16)&255)/255;
    float tag=asfloat(asuint(gloss)|(reused ? 0x80000000u : 0u));
    image[k]=float4(albedo*diffuse+gloss*float3(1,.75,.5),tag);
}
[shader("compute")] [numthreads(16,8,1)]
void direct(uint3 idx:SV_DispatchThreadID) {
#ifdef REGION_ROUTING
    idx.xy+=regionStart(0,idx.z);
#endif
    uint k=idx.y*width+idx.x;
    uint2 item=surface[k];
    float3 p=point(idx.xy,item.x), n=normalAt(item.y);
    finish(k,p,n,item.y,directLight(p,n),false);
}

struct Field { float3 r; float3 g; float3 b; };
Field evaluate(float3 p) {
    Field E;
    E.r=E.g=E.b=0;
#if EXPAND
    [unroll]
#else
    [loop]
#endif
    for(uint i=0;i<LIGHTS;++i) {
        float3 L=panel(p,i);
        float3 c=colors[i&3];
        E.r+=L*c.x; E.g+=L*c.y; E.b+=L*c.z;
    }
    return E;
}
float3 project(Field E, float3 n) {
    return float3(dot(E.r,n),dot(E.g,n),dot(E.b,n));
}

// Exact comparison for a 3e-5 geometric error budget. All positions have
// the same x/y pitch. See the derivation and integer range in the notes.
int sum4(int4 v) { return v.x+v.y+v.z+v.w; }
bool eligible(int4 z, int h, int2 ij) {
    int4 w=int4(3-ij.x,ij.x,3-ij.x,ij.x)*int4(3-ij.y,3-ij.y,ij.y,ij.y);
    int4 dz=z-h;
    int residual=abs(sum4(dz*w));
    int xy=(ij.x*(3-ij.x)+ij.y*(3-ij.y))*65536;
    int4 safe=clamp(dz,-2048,2048);
    int spread=sum4(safe*safe*w)+9*xy;
    int limit=LIGHTS==1 ? 148434069 : 37108517;
    // Optional tighter coefficient for the eight-panel directional experiment.
#ifndef TIGHT
#define TIGHT 0
#endif
#if TIGHT && LIGHTS == 8
    if(h<=49152 && all(z<=49152)) limit=74217034;
#endif
    return all(safe==dz) && residual<=284 && 524288*min(284,residual)+5*spread<=limit;
}

groupshared Field basis[32];
groupshared int depths[32];

// Eight tiles in one workgroup. Each quarter covers one pixel of each
// reflected 2x2 quadrant. The first 32 threads cover all 32 corners.
[shader("compute")] [numthreads(128,1,1)]
void share(uint3 group:SV_GroupID, uint lane:SV_GroupIndex) {
    uint sub=lane>>5, t=(lane&31)>>2;
    uint2 rev=uint2(lane&1,(lane>>1)&1);
    uint2 ij=(3*rev)^uint2(sub&1,sub>>1);
    uint2 px=group.xy*uint2(32,4)+uint2(4*t,0)+ij;
#ifdef REGION_ROUTING
    px+=regionStart(1,group.z);
#endif
    uint k=px.y*width+px.x;
    uint2 item=surface[k];
    float3 p=point(px,item.x), n=normalAt(item.y);
    float3 net=0;
    if(sub==0) {
        Field E=evaluate(p);
        basis[lane]=E;
        depths[lane]=int(item.x);
        net=project(E,n);
    }
    GroupMemoryBarrierWithGroupSync();
    bool reuse=false;
    if(sub!=0) {
        uint j=t*4;
        int4 z=int4(depths[j],depths[j+1],depths[j+2],depths[j+3]);
        reuse=eligible(z,int(item.x),int2(ij));
        [branch] if(reuse) {
            float2 f=float2(ij)/3.0;
            float3 top=lerp(project(basis[j],n),project(basis[j+1],n),f.x);
            float3 bot=lerp(project(basis[j+2],n),project(basis[j+3],n),f.x);
            net=lerp(top,bot,f.y);
        } else net=directLight(p,n);
    }
#ifdef COUNT_REJECTS
    // The feedback experiment requires 32-wide subgroups. Corner lanes
    // never count. A group of 32 interior lanes adds at most one.
    bool failed=WaveActiveAnyTrue(sub!=0 && !reuse);
    if(failed && WaveIsFirstLane()) InterlockedAdd(state[2*cfg.phase+1],1u);
#endif
    finish(k,p,n,item.y,net,reuse);
}
