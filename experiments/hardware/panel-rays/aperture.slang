// An axis-aligned rectangular aperture. One invocation samples a segment.
[[vk::binding(0,0)]] StructuredBuffer<float4> rays;
[[vk::binding(3,0)]] RWStructuredBuffer<float> omega;
static const uint count=131072;
static const float a=0.75f, b=0.5f;
static const float r2=a*a+b*b;
static const float outer=169*r2, inner=64*r2;

float2 product(float2 x, float2 y)
{
    return float2(x.x*y.x-x.y*y.y, x.x*y.y+x.y*y.x);
}

float integral(float3 p)
{
    // Rectangle primitive evaluated at the four limits of integration.
    float4 x=p.x+float4(-a,a,a,-a);
    float4 y=p.y+float4(-b,-b,b,b);
    float4 re=p.z*sqrt(x*x+y*y+p.z*p.z);
    float4 im=x*y*float4(1,-1,1,-1);
#if MODE == 1
    float4 angle=atan2(im,re);
    return (angle.x+angle.y)+(angle.z+angle.w);
#else
    // Combine alternating corner angles before a single atan2.
    float2 first=product(float2(re.x,im.x),float2(re.y,im.y));
    float2 last=product(float2(re.z,im.z),float2(re.w,im.w));
    float2 total=product(first,last);
    return atan2(total.y,total.x);
#endif
}

float expansion(float3 p, bool fourth)
{
    float s=1/dot(p,p);
    float2 uv=p.xy*p.xy*s;
    float2 h=float2(a*a,b*b);
    float factor=1+0.5f*s*(5*dot(h,uv)-r2);
    if(fourth)
    {
        float2 f=h*h*0.2f;
        float g=h.x*h.y/9;
        float m4=dot(f,uv*uv)+6*g*uv.x*uv.y;
        float m22=dot(f+g,uv);
        factor+=(15.0f/8)*s*s*(21*m4-14*m22+(f.x+f.y+2*g));
    }
    return (4*a*b)*p.z*s*sqrt(s)*factor;
}

void emitSegment(uint i, float3 start, float3 step, int method)
{
    [loop] for(uint k=0;k<8;++k)
    {
        float3 p=start+(float(k)+0.5f)*step;
        float value;
#if MODE == 2
        float d2=dot(p,p);
        if(d2>=outer+0.001f) value=expansion(p,false);
        else if(d2>=inner+0.001f) value=expansion(p,true);
        else value=integral(p);
#else
        if(method==2) value=expansion(p,false);
        else if(method==4) value=expansion(p,true);
        else value=integral(p);
#endif
        omega[k*count+i]=value;
    }
}

[shader("compute")]
[numthreads(128,1,1)]
void measure(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x;
    float3 p=rays[i].xyz, q=rays[count+i].xyz;
    float3 step=(q-p)*0.125f;
#if MODE < 3
    emitSegment(i,p,step,0);
#else
#if MODE == 6
    // Deliberately invalid shortcut. Interior distances can be smaller.
    float floor2=min(dot(p,p),dot(q,q));
#elif MODE == 8 || MODE == 9
    // Any direction gives a lower bound by projecting both endpoints.
    // Aim it at the closest point, even on a slanting segment.
    float3 delta=q-p;
    float t=saturate(-dot(p,delta)/max(dot(delta,delta),1.0e-8f));
    float3 axis=p+t*delta;
    float h=max(0,min(dot(axis,p),dot(axis,q)));
    float floor2=h*h/max(dot(axis,axis),1.0e-6f)-0.01f;
#else
    // Nearest point to the origin in the box enclosing this segment.
    float3 low=max(0,max(min(p,q),-max(p,q)));
    float floor2=dot(low,low);
#endif
#if MODE == 7 || MODE == 9
    floor2=WaveActiveMin(floor2);
#endif
#if MODE == 3
    if(floor2>=outer) emitSegment(i,p,step,2);
    else emitSegment(i,p,step,0);
#elif MODE == 4
    if(floor2>=inner) emitSegment(i,p,step,4);
    else emitSegment(i,p,step,0);
#else
    if(floor2>=outer) emitSegment(i,p,step,2);
    else if(floor2>=inner) emitSegment(i,p,step,4);
    else emitSegment(i,p,step,0);
#endif
#endif
}
