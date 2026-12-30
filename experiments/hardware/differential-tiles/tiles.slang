// Eight independently visible horizontal emitters, linear RGB.
[[vk::binding(0,0)]] StructuredBuffer<float4> src;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> target;
static const uint count=131072;
static const float eps=0.0000098f;
static const float sumArea=2.0f;
static const float singleArea=0.25f;

struct Field
{
    float3 value;
    float3 dx;
    float3 dy;
    float3 dz;
};

groupshared float4 pos[128];
groupshared float4 bounds[8];
groupshared uint reject[8];
groupshared uint solo[8];
groupshared Field localFields[128];

float3 offset(uint k) { return src[2*count+16+k].xyz; }
float3 color(uint lamp) { return src[2*count+8+lamp].xyz; }
float3 center(uint lamp) { return src[2*count+lamp].xyz; }

// Specialized reference for a regular square of area 1/4.
// Separate row and column terms before taking each reciprocal.
float grid(float3 c,float3 n,uint taps)
{
    float weight=0;
    if(taps==4)
    {
        [ForceUnroll] for(uint j=0;j<4;j++)
        {
            float3 d=c+float3((j&1)!=0?0.125f:-0.125f,j>=2?0.125f:-0.125f,0);
            float s=dot(d,d);
            weight+=dot(d,n)/(s*s);
        }
    }
    else
    {
        float4 x=c.x+float4(-0.1875f,-0.0625f,0.0625f,0.1875f);
        float4 ss=x*x+c.z*c.z;
        float4 proj=x*n.x+c.z*n.z;
        float4 terms=0;
        [ForceUnroll] for(uint j=0;j<4;++j)
        {
            float y=c.y-0.1875f+0.125f*float(j);
            float4 s=ss+y*y;
            terms+=(proj+n.y*y)/(s*s);
        }
        weight=dot(terms,float4(1));
    }
    return c.z*weight;
}

float specialized(float3 c,float3 n,uint taps)
{
    float sum=0;
    [ForceUnroll] for(uint j=0;j<16;j++)
    {
        if(j<taps)
        {
#if MODE == 9
            float3 d=c+offset(j);
#else
            float2 xy=taps==4 ? float2(j%2,j/2)*0.25f-0.125f
                                : float2(j%4,j/4)*0.125f-0.1875f;
            float3 d=c+float3(xy,0);
#endif
            float s=dot(d,d);
            sum+=dot(n,d)*d.z/(s*s);
        }
    }
    return sum;
}

// Sum moments of 1/r^4 and 1/r^6 before forming the Jacobian.
Field moments(float3 c,uint taps)
{
    float4 x=c.x+float4(-0.1875f,-0.0625f,0.0625f,0.1875f);
    float4 ss=x*x+c.z*c.z;
    float A=0, X=0, Y=0, h=0, hx=0, hy=0, hxx=0, hxy=0, hyy=0;
    [ForceUnroll] for(uint j=0;j<4;j++)
    {
        float y=c.y-0.1875f+0.125f*float(j);
        float4 u=x, v=float4(y);
        if(taps==4)
        {
            if(j!=0) continue;
            u=c.x+float4(-0.125f,0.125f,-0.125f,0.125f);
            v=c.y+float4(-0.125f,-0.125f,0.125f,0.125f);
        }
        float4 r=1/((taps==4 ? u*u+c.z*c.z : ss)+v*v);
        float4 w=r*r, s=w*r;
        A+=dot(w,float4(1));
        X+=dot(w,u);
        Y+=dot(w,v);
        h+=dot(s,float4(1));
        hx+=dot(s,u);
        hy+=dot(s,v);
        hxx+=dot(s,u*u);
        hxy+=dot(s,u*v);
        hyy+=dot(s,v*v);
    }
    float z=c.z;
    Field f;
    f.value=z*float3(X,Y,z*A);
    f.dx=z*float3(A-4*hxx,-4*hxy,-4*z*hx);
    f.dy=z*float3(-4*hxy,A-4*hyy,-4*z*hy);
    f.dz=float3(X-4*z*z*hx,Y-4*z*z*hy,z*(2*A-4*z*z*h));
    return f;
}

float3 direct(float3 p,float3 n,uint mask,uint taps)
{
    float3 sum=0;
    [loop] for(uint j=0;j<8;j++)
    {
        bool visible=(mask&(1u<<j))!=0;
#if MODE != 1
        if(!visible) continue;
#endif
        float3 c=center(j)-p;
#if MODE == 9 || MODE == 12
        float term=specialized(c,n,taps);
#elif MODE == 7 || MODE == 10 || MODE == 8 || MODE == 11
        float term=grid(c,n,taps);
#else
        float term=0;
        [loop] for(uint k=0;k<taps;k+=4)
        {
            [ForceUnroll] for(uint r=0;r<4;r++)
            {
                float3 d=c+offset(k+r);
                float s=dot(d,d);
                term+=dot(n,d)*d.z/(s*s);
            }
        }

#endif
        sum+=color(j)*(visible ? term : 0.0f);
    }
    return (singleArea/taps)*sum;
}

Field differentiate(float3 c,uint taps)
{
    Field a=(Field)0;
    float diagonal=0;
    [loop] for(uint k=0;k<taps;k+=4)
    {
        [ForceUnroll] for(uint r=0;r<4;r++)
        {
            float3 d=c+offset(k+r);
            float inv=1/dot(d,d), weight=inv*inv;
            float3 f=d*(d.z*weight);
            a.value+=f;
#if MODE != 5
            diagonal+=d.z*weight;
            float3 u=f*(4*inv);
            a.dx-=d.x*u;
            a.dy-=d.y*u;
            a.dz+=d*weight-d.z*u;
#endif
        }
    }
    a.dx.x+=diagonal;
    a.dy.y+=diagonal;
    a.dz.z+=diagonal;
    return a;
}

float3 anchor(float4 box,uint hi)
{
#if MODE == 3 || MODE == 4 || (MODE == 8 || MODE == 11)
    return float3(box.xy,hi!=0 ? box.w : box.z);
#else
    return float3(box.xy,(box.z+box.w)*0.5f);
#endif
}

bool fits(float3 a,float3 p,float z)
{
    float3 d=a-p;
    float gap=z-max(a.z,p.z);
    float g2=gap*gap;
#if MODE == 5
    return 4*sumArea*sumArea*dot(d,d)<=eps*eps*g2*g2*g2;
#elif MODE == 6
    // Deliberate error. Ignores the difference in receiver heights.
    return 3*sumArea*dot(d.xy,d.xy)<=eps*g2*g2;
#else
    return 3*sumArea*dot(d,d)<=eps*g2*g2;
#endif
}

uint slot(uint tile,uint k)
{
    return 4*tile+(k%4)+32*(k/4);
}

[shader("compute")]
[numthreads(128,1,1)]
void measure(uint3 id:SV_GroupID,uint t:SV_GroupIndex)
{
    uint x=(id.x%16)*32+(t%32), y=(id.x/16)*4+t/32;
    uint i=y*512+x;
    float4 rec=src[i], mat=src[count+i];
    float3 n=normalize(float3(mat.xy,1));
    uint mask=uint(rec.w), taps=uint(src[2*count].w);
    float z=center(0).z;
    bool reuse=false;
    float3 rgb=0;
#if MODE >= 2 && MODE != 7 && MODE != 9 && MODE != 12
    uint tile=(t%32)/4;
    pos[t]=rec;
    GroupMemoryBarrierWithGroupSync();
    if(t<8)
    {
        float lo=pos[slot(t,0)].z, hi=lo;
        [ForceUnroll] for(uint j=1;j<16;j++)
        {
            float height=pos[slot(t,j)].z;
            lo=min(lo,height);
            hi=max(hi,height);
        }
        float2 middle=(pos[slot(t,0)].xy+pos[slot(t,15)].xy)*0.5f;
        bounds[t]=float4(middle,lo,hi);
        reject[t]=0;
#if (MODE == 8 || MODE == 11)
        // 1/256 pixel spacing in both coordinates.
        float g=z-hi;
        float rho2=4.5f/65536+0.25f*(hi-lo)*(hi-lo);
        solo[t]=uint(3*sumArea*rho2<=eps*g*g*g*g);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    float4 box=bounds[tile];
    uint side=0;
#if MODE == 3 || MODE == 4 || (MODE == 8 || MODE == 11)
    side=uint(rec.z>(box.z+box.w)*0.5f);
#endif
    float3 a=anchor(box,side);
#if (MODE == 8 || MODE == 11)
    if(solo[tile]!=0)
    {
        side=0;
        a.z=0.5f*(box.z+box.w);
    }
#endif
    reuse=fits(a,rec.xyz,z);
#if MODE == 4 || (MODE == 8 || MODE == 11)
    if(!reuse) InterlockedOr(reject[tile],1u);
    GroupMemoryBarrierWithGroupSync();
    reuse=reject[tile]==0;
#endif

    uint workerTile=(t/8)%8;
#if MODE == 3
    bool run=true;
#elif (MODE == 8 || MODE == 11)
    bool run=(reject[workerTile]==0)&&(t<64||solo[workerTile]==0);
#elif MODE == 4
    bool run=reject[workerTile]==0;
#else
    bool run=t<64;
#endif
    if(run)
    {
        float3 base=anchor(bounds[workerTile],t/64);
#if (MODE == 8 || MODE == 11)
        if(solo[workerTile]!=0) base.z=0.5f*(bounds[workerTile].z+bounds[workerTile].w);
#endif
#if MODE == 10 || MODE == 11
        localFields[t]=moments(center(t%8)-base,taps);
#else
        localFields[t]=differentiate(center(t%8)-base,taps);
#endif
    }
    GroupMemoryBarrierWithGroupSync();
    if(reuse)
    {
        float3 delta=a-rec.xyz;
        [ForceUnroll] for(uint j=0;j<8;j++)
        {
            Field f=localFields[side*64+tile*8+j];
            float3 incident=f.value;
#if MODE != 5
            incident+=delta.x*f.dx+delta.y*f.dy+delta.z*f.dz;
#endif
            float w=(mask&(1u<<j))!=0 ? dot(n,incident) : 0;
            rgb+=color(j)*w;
        }
        rgb*=singleArea/taps;
    }
    else
#endif
        rgb=direct(rec.xyz,n,mask,taps);
    // Full-rate material and independent specular term. The sign bit logs reuse.
    float3 axis=normalize(float3(0.14f*rec.x,-0.12f*rec.y,1));
    float spec=mat.w*pow(saturate(dot(n,axis)),128.0f);
    uint flag=reuse?0x80000000u:0u;
    target[i]=float4(rgb*mat.z,asfloat(asuint(spec)|flag));
}
