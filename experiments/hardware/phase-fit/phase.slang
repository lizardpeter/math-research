// Henyey-Greenstein phase function, fixed anisotropy 0.3.
#include "series.slang"
[[vk::binding(0,0)]] StructuredBuffer<float4> scan;
[[vk::binding(3,0)]] RWStructuredBuffer<float> response;

float phase(float x)
{
    float d=1.09f-0.6f*x;
    const float k=0.91f/(4.0f*3.141592653589793f);
#if MODE == 0
    return k/(d*sqrt(d));
#elif MODE == 1
    float u=rsqrt(d);
    return k*u*u*u;
#elif MODE == 2
    return k*pow(d,-1.5f);
#elif MODE == 3
    return p5(x);
#elif MODE == 4
    return p7(x);
#elif MODE == 5
    return p9(x);
#elif MODE == 6
    return p11(x);
#else
    return split9(x);
#endif
}

[shader("compute")]
[numthreads(128,1,1)]
void measure(uint3 id : SV_DispatchThreadID)
{
    float4 row=scan[id.x];
    uint n=uint(row.z);
    float sum=0;
    [loop] for(uint i=0;i<n;++i)
    {
        float x=clamp(row.x+row.y*float(i),-1.0f,1.0f);
        sum+=phase(x);
    }
    response[id.x]=sum/float(n);
}
