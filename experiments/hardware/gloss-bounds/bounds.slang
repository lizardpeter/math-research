// Eight horizontal, square emitters. One scalar glossy channel per receiver.
[[vk::binding(0,0)]] StructuredBuffer<float4> data;
[[vk::binding(3,0)]] RWStructuredBuffer<float2> outputData;
static const uint count=131072;
static const float pi=3.141592653589793f;
static const float allowance=0.000099f;

float fresnel(float f, float x)
{
    float a=1-saturate(x), b=a*a;
    return f+(1-f)*b*b*a;
}

float contribution(float3 d, float3 n, float3 v, float nv, float b, float f)
{
    float inv=rsqrt(dot(d,d));
    float3 l=d*inv;
    float nl=max(0,dot(n,l));
    float3 u=l+v, tangent=cross(n,u);
    float t=dot(tangent,tangent), z=dot(n,u);
    float m=t+z*z, w=(t+b*z*z)/m;
    float g=nl*sqrt(b+(1-b)*nv*nv)+nv*sqrt(b+(1-b)*nl*nl);
    float F=fresnel(f,0.5f*sqrt(m));
    return l.z*inv*inv*nl*b*F/(2*pi*w*w*g);
}

float panel(float3 c,float3 n,float3 v,float nv,float b,float f,uint taps)
{
    if(taps==1) return contribution(c,n,v,nv,b,f);
    float sum=0;
    [loop] for(uint k=0;k<taps;k+=4)
    {
        [ForceUnroll] for(uint j=0;j<4;++j)
            sum+=contribution(c+data[3*count+9+k+j].xyz,n,v,nv,b,f);
    }
    return sum/float(taps);
}

float distanceBound(float3 c,float3 reflection,float radius2)
{
#if MODE == 1
    return 0;
#else
    float inv=rsqrt(dot(c,c));
    float3 delta=c*inv-reflection;
#if MODE == 3 || MODE == 4 || MODE == 6
    // The closest possible separation on the unit sphere.
    float x=max(0.0f,length(delta)-sqrt(2*radius2)*inv);
    return 0.25f*x*x;
#else
    // (a-b)^2 >= a^2/2-b^2, with zero as a second lower bound.
    return max(0.0f,0.125f*dot(delta,delta)-0.5f*radius2*inv*inv);
#endif
#endif
}

[shader("compute")]
[numthreads(128,1,1)]
void measure(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x;
    float4 nr=data[i], vf=data[count+i], config=data[3*count+8];
    float3 n=normalize(nr.xyz), v=normalize(vf.xyz), pos=data[2*count+i].xyz;
    float nv=dot(n,v), b=nr.w*nr.w;
    b*=b;
    float3 mirror=2*nv*n-v;
    float area=config.x, radius2=config.y;
    uint taps=uint(config.z);
    float ceiling=area*b*fresnel(vf.w,0.5f*nv)/(4*pi*nv);
    float remaining=allowance, result=0;
    uint skipped=0;
    [loop] for(uint j=0;j<8;++j)
    {
        float4 emitter=data[3*count+j];
        float3 c=emitter.xyz-pos;
#if MODE != 0
        float lower=distanceBound(c,mirror,radius2);
        float den=b+(1-b)*lower;
        float top=ceiling*emitter.w;
        float bot=den*den*c.z*c.z;
#if MODE == 4
        float cost=top/bot;
        bool omit=cost<=remaining;
#elif MODE == 6
        // Deliberately wrong for a list. Each emitter claims the entire allowance.
        bool omit=top<=allowance*bot;
#else
        bool omit=top<=(allowance/8)*bot;
#endif
#if MODE == 5
        omit=WaveActiveAllTrue(omit);
#endif
        if(omit)
        {
            skipped|=1u<<j;
#if MODE == 4
            remaining-=cost;
#endif
            continue;
        }
#endif
        result+=area*emitter.w*panel(c,n,v,nv,b,vf.w,taps);
    }
    outputData[i]=float2(result,float(skipped));
}
