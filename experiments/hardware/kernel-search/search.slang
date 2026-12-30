// The reference entry stays available as the original hand-written control.
#define MODE 7
#include "../differential-tiles/tiles.slang"

float integrate(float3 c,float3 n)
{
#if AXIS
    c=c.yxz;
    n=n.yxz;
#endif
    float4 axis=c.x+float4(-0.1875f,-0.0625f,0.0625f,0.1875f);
    float4 base=axis*axis+c.z*c.z;
    float4 proj=axis*n.x+c.z*n.z;
    float4 total=0;
    float shortSum=0;
#if FORMULA == 2
    // Collapse both signs of each row offset into one rational function.
    float4 s0=base+c.y*c.y;
    float4 b=proj+n.y*c.y;
    [ForceUnroll] for(uint j=0;j<2;j++)
    {
        float a=0.0625f+0.125f*float(j);
        float4 s=s0+a*a;
        float t=2*c.y*a;
        float4 q=s*s;
        float4 den=q-t*t;
        float4 part=2*(b*(q+t*t)-(2*n.y*a*t)*s)/(den*den);
#else
    [ForceUnroll] for(uint j=0;j<4;j++)
    {
        float y=c.y-0.1875f+0.125f*float(j);
        float4 s=base+y*y;
        float4 p=proj+n.y*y;
#if FORMULA == 0
        float4 part=p/(s*s);
#else
        float4 inv=rcp(s);
        float4 part=p*(inv*inv);
#endif
#endif
#if REDUCE
        shortSum+=dot(part,float4(1));
#else
        total+=part;
#endif
    }
#if REDUCE
    return c.z*shortSum;
#else
    return c.z*dot(total,float4(1));
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void candidate(uint3 id:SV_GroupID,uint t:SV_GroupIndex)
{
    uint x=(id.x%16)*32+(t%32), y=(id.x/16)*4+t/32;
    uint i=y*512+x;
    float4 rec=src[i], mat=src[count+i];
    float3 n=normalize(float3(mat.xy,1));
    uint mask=uint(rec.w);
    float3 rgb=0;
#if WALK == 2
    // The lowest bit first preserves per-receiver summation order.
    [loop] while(mask!=0){
        uint j=uint(firstbitlow(mask));
        mask&=mask-1u;
#else
#if WALK == 1
    [ForceUnroll]
#else
    [loop]
#endif
    for(uint j=0;j<8;j++){
        if((mask&(1u<<j))==0) continue;
#endif
        rgb+=color(j)*integrate(center(j)-rec.xyz,n);
    }
    rgb*=singleArea/16;
    float3 axis=normalize(float3(0.14f*rec.x,-0.12f*rec.y,1));
    float spec=mat.w*pow(saturate(dot(n,axis)),128.0f);
    target[i]=float4(rgb*mat.z,spec);
}
