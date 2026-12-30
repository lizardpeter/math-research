// Isolate one monochrome GGX lobe under a unit emitter.
[[vk::binding(0,0)]] StructuredBuffer<float4> inputs;
[[vk::binding(3,0)]] RWStructuredBuffer<float> outputValue;
static const uint count=131072;

float fifth(float t)
{
#if MODE == 0
    return pow(t,5.0f);
#else
    float s=t*t;
    return (s*s)*t;
#endif
}

float evalLobe(float3 n, float3 v, float3 l, float r, float f)
{
    float nl=dot(n,l);
    if(nl<=0) return 0;
    float nv=max(dot(n,v),1e-4f);
    float a=r*r, b=a*a;
    float g=nl*sqrt(b+(1-b)*nv*nv)+nv*sqrt(b+(1-b)*nl*nl);
    float3 u=v+l;
#if MODE == 8 || MODE == 9
    // Exact unit vectors obey (v+l) dot (v-l) = 0. Remove the residual.
#if MODE == 9
    if(dot(u,u)<0.04f)
#endif
    {
        float3 axis=v-l;
        u-=axis*(dot(u,axis)/max(dot(axis,axis),1e-10f));
    }
#endif
    float vh, d;
#if MODE <= 2
    float3 h=normalize(u);
    float nh=saturate(dot(n,h));
    vh=saturate(dot(v,h));
    d=1+nh*nh*(b-1);
#elif MODE == 3
    // Unit-vector identity. Cancellation can erase the off-axis displacement.
    float m=max(2+2*dot(v,l),1e-12f);
    float z=nv+nl;
    vh=saturate(0.5f*sqrt(m));
    d=1+(b-1)*saturate(z*z/m);
#else
    float t;
#if MODE == 6
    // Orthogonal frame for normals in the upper hemisphere.
    float c=1/(1+n.z);
    float3 e=float3(1-c*n.x*n.x,-c*n.x*n.y,-n.x);
    float3 k=float3(-c*n.x*n.y,1-c*n.y*n.y,-n.y);
    float2 xy=float2(dot(e,u),dot(k,u));
    t=dot(xy,xy);
#else
    float3 perp=cross(n,u);
    t=dot(perp,perp);
#endif
    float z=dot(n,u);
    float m=t+z*z;
#if MODE == 4
    vh=saturate(dot(v,u)*rsqrt(dot(u,u)));
#else
    vh=saturate(0.5f*sqrt(m));
#endif
    d=(t+b*z*z)/m;
#endif
    float F=f+(1-f)*fifth(1-vh);
#if MODE < 2
    float distribution=b/(3.141592653589793f*d*d);
    return nl*(distribution*(0.5f/g)*F);
#elif MODE == 7
    float w=m/(t+b*z*z);
    return (0.5f/3.141592653589793f)*nl*b*F*w*w/g;
#else
    return (0.5f/3.141592653589793f)*nl*b*F/(d*d*g);
#endif
}

[shader("compute")]
[numthreads(128,1,1)]
void measure(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x;
    float4 nr=inputs[i], vf=inputs[count+i];
    float3 n=normalize(nr.xyz), v=normalize(vf.xyz);
    float3 pos=inputs[2*count+i].xyz;
    [loop] for(uint j=0;j<8;++j)
    {
        float3 l=normalize(inputs[3*count+j].xyz-pos);
        outputValue[j*count+i]=evalLobe(n,v,l,nr.w,vf.w);
    }
}
