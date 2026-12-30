// Orthographic wall, 8 m by 4.5 m. Incoming field of a bank of planar emitters.
// Lighting before albedo, exposure or any tone curve. All samples are unoccluded.
// The cubic and the public LTC control are described in the polygon-edge study.
struct Config { uint count; float height; uint stride; float limit; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint> packedNormals;
[[vk::binding(1,0)]] RWStructuredBuffer<float> image;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> lattice;
static const uint width=2560, height=1440;
static const float pitch=1.0/320.0;
static const float2 halfSize=float2(0.5,0.2);

float3 edge<let P:bool>(float3 a, float3 b) {
    float x=dot(a,b);
    float k;
    if(P) {
        // Supplied only with emitters far enough for 0.875 <= x <= 1.
        float z=1.0-x;
        k=mad(mad(mad(0.010194059f,z,0.021132188f),z,0.053053882f),z,0.15915494f);
    } else {
        float t=abs(x);
        float p=((0.0145206*t+0.4965155)*t+0.8543985)/((t+4.1616724)*t+3.4175940);
        k=x>0 ? p : 0.5*rsqrt(max(1.0-x*x,1e-7))-p;
    }
    return cross(a,b)*k;
}

float2 center(uint i) {
    if(cfg.count==1) return 0;
    return float2(float(i%4)*1.6-2.4, (i<4) ? -0.9 : 0.9);
}

float3 field<let P:bool>(float2 wall) {
    float3 net=0;
    [loop] for(uint i=0;i<cfg.count;++i) {
        float2 d=center(i)-wall;
        float3 a=normalize(float3(d+float2(-.5,-.2),cfg.height));
        float3 b=normalize(float3(d+float2( .5,-.2),cfg.height));
        float3 c=normalize(float3(d+float2( .5, .2),cfg.height));
        float3 f=normalize(float3(d+float2(-.5, .2),cfg.height));
        net+=edge<P>(a,b)+edge<P>(b,c)+edge<P>(c,f)+edge<P>(f,a);
    }
    return net*3.141592653589793;
}
float3 normalAt(uint k) {
    uint t=packedNormals[k];
    return normalize(float3((float2(t&255,(t>>8)&255)-127.5)*(.04/127.5),1));
}
float2 point(float2 p) {return (p-float2(1280,720))*pitch;}

void direct<let P:bool>(uint2 p){
    uint k=p.y*width+p.x;
    image[k]=dot(field<P>(point(float2(p)+.5)),normalAt(k));
}
void nodes<let P:bool>(uint2 p, uint s) {
    if(p.x>width/s || p.y>height/s)return;
    float2 wall=point(float2(p*s));
    float r=.5*s*pitch;
    // Bound applies to the cell for which this is the top left vertex.
    float total=0;
    [loop] for(uint i=0;i<cfg.count;++i) {
        float2 separation=max(abs(center(i)-(wall+r))-halfSize-r,0.0);
        float d2=dot(separation,separation)+cfg.height*cfg.height;
        total+=6*.4*r*r/(d2*d2);
    }
    lattice[p.y*(width/s+1)+p.x]=float4(field<P>(wall),total);
}
void reconstruct<let P:bool>(uint2 p, uint s) {
    uint row=width/s+1;
    uint q=(p.y/s)*row+p.x/s;
    float4 a=lattice[q];
    float3 incoming;
    [branch] if(a.w<=cfg.limit) {
        float2 uv=(float2(p%s)+.5)/float(s);
        float3 top=lerp(a.xyz,lattice[q+1].xyz,uv.x);
        float3 bot=lerp(lattice[q+row].xyz,lattice[q+row+1].xyz,uv.x);
        incoming=lerp(top,bot,uv.y);
    } else incoming=field<P>(point(float2(p)+.5));
    uint k=p.y*width+p.x;
    image[k]=dot(incoming,normalAt(k));
}
[shader("compute")][numthreads(16,8,1)] void full(uint3 id:SV_DispatchThreadID){direct<false>(id.xy);}
[shader("compute")][numthreads(16,8,1)] void cubic(uint3 id:SV_DispatchThreadID){direct<true>(id.xy);}
[shader("compute")][numthreads(16,8,1)] void grid(uint3 id:SV_DispatchThreadID){nodes<false>(id.xy,cfg.stride);}
[shader("compute")][numthreads(16,8,1)] void polygrid(uint3 id:SV_DispatchThreadID){nodes<true>(id.xy,cfg.stride);}
[shader("compute")][numthreads(16,8,1)] void finish(uint3 id:SV_DispatchThreadID){reconstruct<false>(id.xy,cfg.stride);}
[shader("compute")][numthreads(16,8,1)] void polyfinish(uint3 id:SV_DispatchThreadID){reconstruct<true>(id.xy,cfg.stride);}
[shader("compute")][numthreads(16,8,1)] void grid4(uint3 id:SV_DispatchThreadID){nodes<false>(id.xy,4);}
[shader("compute")][numthreads(16,8,1)] void polygrid4(uint3 id:SV_DispatchThreadID){nodes<true>(id.xy,4);}
[shader("compute")][numthreads(16,8,1)] void finish4(uint3 id:SV_DispatchThreadID){reconstruct<false>(id.xy,4);}
[shader("compute")][numthreads(16,8,1)] void polyfinish4(uint3 id:SV_DispatchThreadID){reconstruct<true>(id.xy,4);}
[shader("compute")][numthreads(16,8,1)] void grid2(uint3 id:SV_DispatchThreadID){nodes<false>(id.xy,2);}
[shader("compute")][numthreads(16,8,1)] void finish2(uint3 id:SV_DispatchThreadID){reconstruct<false>(id.xy,2);}
