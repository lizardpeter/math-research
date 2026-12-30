// Eight axis-aligned rectangular lights. The controls are the previous
// shader's direct entry, with the same material and moving highlight.
#include "../../rendering/curved-reuse/curved.slang"
#include "fit.slang"

float4 factor(float4 z) {
#if FIT==0
    return mad(mad(mad(C3,z,C2),z,C1),z,C0);
#elif FIT==1
    return mad(z*z,mad(C3,z,C2),mad(C1,z,C0));
#elif FIT==2
    return mad(mad(Q2,z,Q1),z,Q0);
#else
    return mad(L1,z,L0);
#endif
}

float4 edgeWeights(float3 d) {
    float4 adjacent, inv;
#if FORM==0
    float3 a=d+float3(-.5,-.2,0), b=d+float3(.5,-.2,0);
    float3 c=d+float3(.5,.2,0), f=d+float3(-.5,.2,0);
    float4 w=rsqrt(float4(dot(a,a),dot(b,b),dot(c,c),dot(f,f)));
    inv=w*w.yzwx;
    adjacent=float4(dot(a,b),dot(b,c),dot(c,f),dot(f,a));
#else
    float x=d.x,y=.4*d.y;
    float t=dot(d,d)+.29;
    float4 mid=t+float4(-y,x,y,-x);
    adjacent=mid-float4(.5,.08,.5,.08);
#if FORM==1
    float4 w=rsqrt(mid.xxzz+float4(-x,x,x,-x));
    inv=w*w.yzwx;
#else
    float4 delta=float4(x,y,x,y);
    inv=rsqrt(mid*mid-delta*delta);
#endif
#endif
#if AUDIT
    return 1-adjacent*inv;
#else
    return inv*factor(1-adjacent*inv);
#endif
}

float projected(float3 d,float3 n,float4 q) {
#if PROJECT==0
    // Exact axis-aligned edge crosses before normalization.
    float3 value=q.x*float3(0,d.z,.2-d.y)+q.y*float3(-.4*d.z,0,.4*(d.x+.5))
                 +q.z*float3(0,-d.z,d.y+.2)+q.w*float3(.4*d.z,0,.4*(.5-d.x));
    return dot(n,value);
#else
    float u=.4*(q.w-q.y),v=q.x-q.z;
    float sum=(q.x+q.z)+(q.y+q.w);
    return u*(n.x*d.z-n.z*d.x)+v*(n.y*d.z-n.z*d.y)+.2*n.z*sum;
#endif
}
[shader("compute")] [numthreads(16,8,1)]
void search(uint3 idx:SV_DispatchThreadID) {
    uint k=idx.y*width+idx.x;
    uint2 item=surface[k];
    float3 p=point(idx.xy,item.x), n=normalAt(item.y);
    float3 answer=0;
    float low=1,high=0;
#if EXPAND
    [unroll]
#else
    [loop]
#endif
    for(uint i=0;i<8;++i) {
        float3 d=float3(float(i&3)-1.5, i<4 ? -.625 : .625, 3.5+.25*(i&3))-p;
        float4 q=edgeWeights(d);
#if AUDIT
        low=min(low,min(min(q.x,q.y),min(q.z,q.w)));
        high=max(high,max(max(q.x,q.y),max(q.z,q.w)));
#else
        answer+=colors[i&3]*projected(d,n,q);
#endif
    }
#if AUDIT
    image[k]=float4(low,high,0,0);
#else
    finish(k,p,n,item.y,answer*3.141592653589793,false);
#endif
}
