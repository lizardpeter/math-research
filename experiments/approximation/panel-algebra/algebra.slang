// Eight axis-aligned rectangular lights. The controls are the previous
// shader's direct entry, with the same material and moving highlight.
#include "../../rendering/curved-reuse/curved.slang"
#include "weights.slang"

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
