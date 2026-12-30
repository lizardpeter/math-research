// Optical depth per cell is a exp(-i h) + b. The first sample includes the ray offset.
[[vk::binding(0,0)]] StructuredBuffer<float> payload;
[[vk::binding(3,0)]] RWStructuredBuffer<float> result;
static const uint count=131072;
static const uint cells=20;
float light(uint ray,uint k) { return payload[(3+k)*count+ray]; }

float march(uint ray,float a,float h,float b)
{
    float sum=0, T=1;
    float q=exp(-h);
#if MODE == 2 || MODE == 11 || MODE == 12
    [ForceUnroll]
#else
    [loop]
#endif
    for(uint k=0;k<cells;k++)
    {
#if MODE == 0
        float depth=b+a*exp(-float(k)*h);
#else
        float depth=b+a;
        a*=q;
#endif
        float factor=exp(-depth);
        sum+=light(ray,k)*T*(1-factor);
        T*=factor;
        if(T<0.01f) break;
    }
    return sum;
}

// (1-exp(-x))/x, including its removable singularity.
float phi(float x)
{
    return 1-x*(0.5f-x*(1.0f/6-x*(1.0f/24-x*(1.0f/120-x/720))));
}
float transmission(float a, float h, float b, float n)
{
    float p=n*h;
    float weight;
    if(abs(h)<0.01f) weight=n*phi(p)/phi(h);
    else weight=(1-exp(-p))/(1-exp(-h));
    return exp(-b*n-a*weight);
}

float integrate(uint ray,float a,float h,float b)
{
#if MODE <= 2
    return march(ray,a,h,b);
#else
    // Conservative screen for rays that might reach the cutoff.
    bool fixedCost=20*(b+a*exp(max(0.0f,-19*h)))<=4.59f;
#if MODE == 12
    fixedCost=WaveActiveAllTrue(fixedCost);
#endif
    if(!fixedCost) return march(ray,a,h,b);
    float v=light(ray,0);
#if MODE == 8 || MODE == 9 || MODE == 11 || MODE == 12
    float T=1, sum=0, q=exp(-h);
    [ForceUnroll] for(uint k=0;k<cells;k++)
    {
#if MODE == 8
        float factor=exp(-b-a*exp(-float(k)*h));
#else
        float factor=exp(-b-a);
        a*=q;
#endif
        sum+=T*(1-factor)*light(ray,k);
        T*=factor;
    }
    return sum;
#elif MODE == 6 || MODE == 7
    bool same=true;
#if MODE == 6
    [ForceUnroll]
    for(uint k=1;k<cells;k++) same= same & (light(ray,k)==v);
#else
    // Deliberately ignores interior changes.
    same=light(ray,cells-1)==v;
#endif
    if(!same) return march(ray,a,h,b);
    return v*(1-transmission(a,h,b,cells));
#else
    float sum=v;
    float q=exp(-h);
    float tau=0;
#if MODE == 5 || MODE == 10
    [ForceUnroll]
#else
    [loop]
#endif
    for(uint k=1;k<cells;k++)
    {
        float w=light(ray,k);
#if MODE == 3
        if(v!=w) sum+=(w-v)*transmission(a,h,b,k);
#else
        tau+=a+b;
        a*=q;
#if MODE == 10
        sum+=(w-v)*exp(-tau);
#else
        if(v!=w) sum+=(w-v)*exp(-tau);
#endif
#endif
        v=w;
    }
#if MODE == 3
    return sum-v*transmission(a,h,b,cells);
#else
    return sum-v*exp(-(tau+a+b));
#endif
#endif
#endif
}

[shader("compute")]
[numthreads(128,1,1)]
void measure(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x;
    result[i]=integrate(i,payload[i],payload[count+i],payload[2*count+i]);
}
