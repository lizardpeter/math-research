// Same blocker search, rings, plane and comparison sampler as study 78.
// ROUTE 1 tests a square. ROUTE 2 tests four sectors. 3 audits each tap.
// 4 deliberately ignores the sector's spatial extent. 5 audits the square.
#define MODE 0
#include "../continuous-shadows/limits.slang"
[[vk::binding(0,0)]] StructuredBuffer<uint4> receivers;
[[vk::binding(3,0)]] RWStructuredBuffer<float> visibility;
[[vk::binding(0,1)]] Texture2D<float> d32;
[[vk::binding(1,1)]] SamplerComparisonState linearPCF;


// Inputs are global texel centers and displacements in texels. A sector
// stays within one signed quadrant. Include both bilinear neighbors and
// outward padding. Use a level only if its four corners cover every cell.
uint decideGroup(float2 center, float2 dlo, float2 dhi,
                 int2 start, int side, float plane, float2 dz, float A, float L)
{
    int2 stop = start + side - 1;
    int2 lo = max(start, int2(floor(center + dlo)) - 2);
    int2 hi = min(stop, int2(floor(center + dhi)) + 2);
#if ROUTE == 4
    lo = hi = int2(center);
#endif
    bool fine = all(((hi >> 5) - (lo >> 5)) <= 1);
    if (!fine && any(((hi >> 7) - (lo >> 7)) > 1))
        return 0;
    uint logSize = fine ? 5 : 7;
    uint2 a = uint2(lo) >> logSize, b = uint2(hi) >> logSize;
    uint4 at = uint4(a.x,b.x,a.x,b.x) + (DIM >> logSize) * uint4(a.y,a.y,b.y,b.y);
    float2 bounds;
    [branch] if (fine)
        bounds = mergeRanges(mergeRanges(fineRanges[at.x],fineRanges[at.y]),
                             mergeRanges(fineRanges[at.z],fineRanges[at.w]));
    else
        bounds = mergeRanges(mergeRanges(broadRanges[at.x],broadRanges[at.y]),
                             mergeRanges(broadRanges[at.z],broadRanges[at.w]));
    float2 dx = dz * dlo, dy = dz * dhi;
    float2 low = min(dx,dy), high = max(dx,dy);
    float upper = saturate(A - L / max(0.125f, plane + high.x + high.y));
    float lower = saturate(A - L / max(0.125f, plane + low.x + low.y));
    if (bounds.x >= upper + 0.000008f) return 1;
    if (bounds.y < lower - 0.000008f) return 2;
    return 0;
}

float shade(uint4 q)
{
    uint2 xy=uint2(q.x&65535,q.x>>16);
    float side=float(q.z>>16);
    float2 origin=floor(float2(xy)/side)*side;
    float pad=1.5f/side;
    float2 uv=clamp((float2(xy)+0.5f-origin)/side,pad,1-pad);
    float z=asfloat(q.y), radius=asfloat(q.w);
    float2 tilt=float2(int(q.z<<24)>>24,int(q.z<<16)>>24)/32;
    const float nearZ=0.125f, farZ=48, spread=2;
    const float A=farZ/(farZ-nearZ), L=nearZ*A;
    float metres=spread*z;
    float2 gradient=tilt*metres;
    float size=metres/side;
    float searchUV=clamp(radius*3/metres,2/side,0.08f);
    float width=1.0f;
    float sum=0;
    uint n=0;
    [ForceUnroll] for(uint k=0;k<16;k++){
        float2 offset=(float2(k%4,k/4)-1.5f)*0.5f;
        float2 at=clamp(uv+searchUV*offset,pad,1-pad);
        float code=d32.Load(int3(int2(origin+at*side),0));
        float t=L/(A-code);
        if(t<z+dot(gradient,at-uv)-2*size){
            sum+=t;
            ++n;
        }
    }
    if(n>0){
        float mean=sum/n;
        width=clamp(radius*(z-mean)/(mean*size),1.0f,side*0.1f);
    }
    uint taps = width<=2 ? 5u : (width<=8 ? 16u : 32u);
    float acc = 0;
    uint audit = 0;
#if ROUTE == 1 || ROUTE == 5
    const bool sectors = false;
#else
    const bool sectors = true;
#endif
    uint sizeOfGroup = sectors && taps == 32 ? 8u : taps;
    [loop] for (uint first=0; first<taps; first+=sizeOfGroup) {
        uint status=0;
        // Routes 6 and 7 keep the loop partition and always do all samples.
        [branch] if (taps == 32 && ROUTE < 6) {
            float span=width*0.95f;
            float2 lo=-span, hi=span;
            if (sectors) {
                // Tap angle = (2 pi k + 0.75) / 32, strictly within
                // the quadrant of floor(k/8). Clamping moves toward zero.
                float2 signDir=float2(first==0 || first==24 ? 1 : -1,first<16 ? 1 : -1);
                lo=min(0.0f,signDir*span);
                hi=max(0.0f,signDir*span);
            }
            status=decideGroup(origin+uv*side,lo-0.01f,hi+0.01f,
                               int2(origin),int(side),z-size,gradient/side,A,L);
        }
#if ROUTE == 3 || ROUTE == 5
        audit |= status << (first>>2);
#else
        [branch] if (status==2) continue;
        [branch] if (status==1) {
            if (!sectors) return 1.0f;
            // Preserve ordered additions if earlier taps were fractional.
            [ForceUnroll] for(uint j=0;j<8;++j) acc+=1.0f;
            continue;
        }
#endif
#if ROUTE == 7
        [loop] for (uint base=first; base<first+sizeOfGroup; base+=4) {
            [ForceUnroll] for (uint j=0; j<4; ++j) {
                uint k=base+j;
                if (k>=first+sizeOfGroup) continue;
                // Two interleaved rings preserve the same tap pattern in every method.
                float angle=(6.28318530718f*float(k)+0.75f)/float(taps);
                float distance=(k%2==0 ? 0.95f : 0.42f)*width;
                float2 local=clamp(uv+float2(cos(angle),sin(angle))*(distance/side),pad,1-pad);
                float t=max(nearZ,z-size+dot(gradient,local-uv));
                float sampleValue=d32.SampleCmpLevelZero(linearPCF,(origin+local*side)/DIM,saturate(A-L/t));
                acc+=sampleValue;
            }
        }
#else
        [loop] for(uint k=first;k<first+sizeOfGroup;k++){
            // Two interleaved rings preserve the same tap pattern in every method.
            float angle=(6.28318530718f*float(k)+0.75f)/float(taps);
            float distance=(k%2==0 ? 0.95f : 0.42f)*width;
            float2 local=clamp(uv+float2(cos(angle),sin(angle))*(distance/side),pad,1-pad);
            float t=max(nearZ,z-size+dot(gradient,local-uv));
            float sampleValue=d32.SampleCmpLevelZero(linearPCF,(origin+local*side)/DIM,saturate(A-L/t));
#if ROUTE == 3 || ROUTE == 5
            if ((status==1 && sampleValue!=1) || (status==2 && sampleValue!=0)) audit |= 256;
#endif
            acc+=sampleValue;
        }
#endif
    }
#if ROUTE == 3 || ROUTE == 5
    return float(audit);
#else
    return acc/float(taps);
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void query(uint3 tid : SV_DispatchThreadID)
{
    visibility[tid.x] = shade(receivers[tid.x]);
}
