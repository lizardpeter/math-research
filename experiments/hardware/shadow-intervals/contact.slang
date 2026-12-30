// Integer blocker estimate followed by a variable-radius bilinear PCF.
#define K 3
#define PATH 0
#define PROOF 0
#include "../depth-textures/filter.slang"

// Even an outer tap with a positive subpixel phase cannot reach beyond
// the next 8x8 block. Keep the aggregate inside its own atlas quadrant.
[shader("compute")] [numthreads(128,1,1)]
void grow(uint3 tid:SV_DispatchThreadID)
{
    int2 p=int2(tid.x&255,tid.x>>8);
    float2 value=float2(1,0);
    [ForceUnroll] for(int y=-1;y<=1;y++)
        [ForceUnroll] for(int x=-1;x<=1;x++)
            value=joinBounds(value,blocks[slot(clamp(p+int2(x,y),p&~127,p|127))]);
    expanded[tid.x]=value;
}

uint widthFrom(uint z,uint sum,uint n)
{
    // This also gives 1 when n=0. All inputs to the division are integers.
    return min(7u,1u+4u*(z*n-sum)/max(1u,max(sum,1024u*n)));
}

bool resolved(float2 limits,float z)
{
    return z<=limits.x || z>limits.y;
}

[shader("compute")] [numthreads(128,1,1)]
void query(uint3 tid:SV_DispatchThreadID)
{
    uint4 q=queries[tid.x];
    int2 p=int2(q.xy&65535), slope=int2(q.xy)>>16;
    uint z=uint(clamp(int(q.z)-max(abs(slope.x),abs(slope.y)),0,65536));
    float threshold=float(z)*(1.0/65536);
    int2 lo=p&~1023, hi=lo+1023;
    int2 phase=int2(q.w&15,(q.w>>4)&15);

#if TEST == 1 || TEST >= 5 || TEST == 2
    float2 box=expanded[slot(p>>3)];
    [branch] if(resolved(box,threshold)){
        output[tid.x]=threshold<=box.x ? 4096 : 0;
        return;
    }
#if TEST == 2 || TEST >= 5
    uint bottom=uint(box.x*65536.0);
#if TEST == 2
    int cap=int(widthFrom(z,bottom,1));
    bool small=cap<=3;
#else
    // Division-free certificate of radius one.
    int cap=1;
    bool small=4u*(z-bottom)<max(1024u,bottom);
#endif
#if TEST != 6
    [branch] if(small){
        float2 narrow=cover(max(lo,p-cap)>>3,min(hi,p+cap+1)>>3);
        [branch] if(resolved(narrow,threshold)){
            output[tid.x]=threshold<=narrow.x ? 4096 : 0;
            return;
        }
    }
#endif
#endif
#endif

    int r=1;
#if TEST >= 6
    // A bound of one fixes the radius even when visibility is mixed.
    [branch] if(!small)
#endif
    {
        uint sum=0,n=0;
        int4 offsets=int4(-7,-2,2,7);
        [ForceUnroll] for(int y=0;y<4;y++)
            [ForceUnroll] for(int x=0;x<4;x++){
                int2 where=clamp(p+int2(offsets[x],offsets[y]),lo,hi);
                uint d=uint(depth.Load(int3(where,0))*65536);
                sum+=d<z ? d : 0u;
                n+=uint(d<z);
            }
#if TEST == 4
        // Deliberately invalid control. A sparse search can miss a blocker.
        [branch] if(n==0){
            output[tid.x]=4096;
            return;
        }
#endif
        r=int(widthFrom(z,sum,n));
    }
#if TEST == 3
    [branch] if(r<=3){
        float2 known=cover(max(lo,p-r)>>3,min(hi,p+r+1)>>3);
        [branch] if(resolved(known,threshold)){
            output[tid.x]=threshold<=known.x ? 4096 : 0;
            return;
        }
    }
#endif
    int4 taps=int4(-16,-5,5,16)*r;
    float result=0;
    [ForceUnroll] for(int j=0;j<4;j++)
        [ForceUnroll] for(int i=0;i<4;i++){
            int2 at=clamp(16*p+phase+int2(taps[i],taps[j]),16*lo,16*hi);
            result+=depth.SampleCmpLevelZero(compareDepth,
                (float2(at)*(1.0/16)+0.5)*pixel,threshold)*256;
        }
    output[tid.x]=result;
}
