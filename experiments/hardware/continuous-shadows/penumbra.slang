// A square blocker pattern and a ring of continuously scaled comparison taps.
#include "limits.slang"
[[vk::binding(0,0)]] StructuredBuffer<uint4> receivers;
[[vk::binding(3,0)]] RWStructuredBuffer<float> visibility;
[[vk::binding(0,1)]] Texture2D<float> d32;
[[vk::binding(1,1)]] SamplerComparisonState linearPCF;

float shade(uint4 q)
{
    uint2 xy=uint2(q.x&65535,q.x>>16);
    float side=float(q.z>>16);
    float2 origin=floor(float2(xy)/side)*side;
    float pad=1.5f/side;
    float2 uv=clamp((float2(xy)+0.5f-origin)/side,pad,1-pad);
    float z=asfloat(q.y), radius=asfloat(q.w);
    float2 tilt=float2(int(q.z<<24)>>24,int(q.z<<16)>>24)/32;
    const float nearZ=0.125f, farZ=48, spread=2;
    const float A=farZ/(farZ-nearZ), L=nearZ*A;
    float metres=spread*z;
    float2 gradient=tilt*metres;
    float size=metres/side;
    float searchUV=clamp(radius*3/metres,2/side,0.08f);
    uint action=0;
#if MODE == 1 || MODE == 2 || MODE == 3 || MODE == 5
    action=certify(origin,side,uv,z,nearZ,farZ,spread,radius,searchUV,gradient);
#if MODE == 5
    return float(action);
#else
    [branch] if(action>=2) return float((action&2u)!=0);
#endif
#endif
#if MODE != 5
    float width=1.0f;
#if MODE != 6
    [branch] if((action&1u)==0){
        float sum=0;
        uint n=0;
        [ForceUnroll] for(uint k=0;k<16;k++){
            float2 offset=(float2(k%4,k/4)-1.5f)*0.5f;
            float2 at=clamp(uv+searchUV*offset,pad,1-pad);
            float code=d32.Load(int3(int2(origin+at*side),0));
            float t=L/(A-code);
            if(t<z+dot(gradient,at-uv)-2*size){
                sum+=t;
                ++n;
            }
        }
        if(n>0){
            float mean=sum/n;
            width=clamp(radius*(z-mean)/(mean*size),1.0f,side*0.1f);
        }
    }
#endif
#if MODE == 4
    return width;
#else
    uint taps=width<=2 ? 5u : (width<=8 ? 16u : 32u);
    float acc=0;
    [loop] for(uint k=0;k<taps;k++){
        // Two interleaved rings preserve the same tap pattern in every method.
        float angle=(6.28318530718f*float(k)+0.75f)/float(taps);
        float distance=(k%2==0 ? 0.95f : 0.42f)*width;
        float2 local=clamp(uv+float2(cos(angle),sin(angle))*(distance/side),pad,1-pad);
        float t=max(nearZ,z-size+dot(gradient,local-uv));
        acc+=d32.SampleCmpLevelZero(linearPCF,(origin+local*side)/DIM,saturate(A-L/t));
    }
    return acc/float(taps);
#endif
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void query(uint3 tid:SV_DispatchThreadID)
{
    visibility[tid.x]=shade(receivers[tid.x]);
}
