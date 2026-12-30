// Finite, forward perspective depth with 0 < nearZ < farZ. One bit
// certifies the floor radius. Two others certify uniform visibility.
#ifndef DIM
#define DIM 2048
#endif
[[vk::binding(1,0)]] StructuredBuffer<float2> fineRanges;
[[vk::binding(2,0)]] StructuredBuffer<float2> broadRanges;

float2 mergeRanges(float2 a,float2 b)
{
    return float2(min(a.x,b.x),max(a.y,b.y));
}

float2 rangeAround(int2 p,int2 lo,int2 hi,bool smallBox)
{
    int pad=smallBox ? 15 : 63;
    uint shift=smallBox ? 5 : 7;
    uint stride=DIM>>shift;
    uint2 a=uint2(max(lo,p-pad))>>shift;
    uint2 b=uint2(min(hi,p+pad))>>shift;
    uint4 at=uint4(a.x,b.x,a.x,b.x)+stride*uint4(a.y,a.y,b.y,b.y);
    if(smallBox)
        return mergeRanges(mergeRanges(fineRanges[at.x],fineRanges[at.y]),
                           mergeRanges(fineRanges[at.z],fineRanges[at.w]));
    return mergeRanges(mergeRanges(broadRanges[at.x],broadRanges[at.y]),
                       mergeRanges(broadRanges[at.z],broadRanges[at.w]));
}

uint certify(float2 origin,float side,float2 uv,float z,float nearZ,float farZ,
             float spread,float radius,float scanUV,float2 gradient)
{
    // Coordinates here are local UV and global integer texel origins.
    int2 lo=int2(origin), hi=lo+int(side)-1;
    int2 p=lo+int2(uv*side);
    float footprint=scanUV*side;
#if MODE == 3
    // Intentionally invalid control. This misses nearby blockers.
    float2 bounds=fineRanges[(p.x>>5)+(p.y>>5)*(DIM/32)];
    bool smallBox=true;
#else
    if(footprint>62.75f) return 0;
    bool smallBox=footprint<=14.75f;
    float2 bounds=rangeAround(p,lo,hi,smallBox);
#endif
    float A=farZ/(farZ-nearZ);
    float L=nearZ*A;
    float guard=0.000008f;
    float centerD=A-L/z;
    float delta=max(0.0f,centerD-bounds.x+guard);
    float upper=delta*(radius*side)/(spread*L)*1.0001f+0.0001f;
    uint flag=uint(upper<=1.0f);
#if MODE != 1
    // Use a wider spatial allowance for the two bilinear neighbors.
    float w=max(1.0f,upper);
    if(w<=(smallBox ? 13.75f : 61.75f)){
        float extent=(abs(gradient.x)+abs(gradient.y))*((w+0.01f)/side);
        float plane=z-spread*z/side;
        float high=saturate(A-L/max(nearZ,plane+extent));
        float low=saturate(A-L/max(nearZ,plane-extent));
        if(bounds.x>=high+guard) flag|=2u;
        if(bounds.y<low-guard) flag|=4u;
    }
#endif
    return flag;
}
