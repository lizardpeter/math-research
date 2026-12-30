// Reuse the same query and fallback for all four-word uncompressed planes.
// FIT 1, 2 and 3 use the previous build entry with MODE 2, 4 and 6.
// FIT 4 picks a residual range, 5 takes five medians, 6 fits all taps,
// and 7 uses the receiver's slopes at the instant of construction.
#include "../paired-bounds/bounds.slang"

int medianFive(int a,int b,int c,int d,int e){
    int hi=min(max(a,b),max(c,d));
    int lo=max(min(a,b),min(c,d));
    return med(hi,lo,e);
}
int2 estimate(uint p){
    int2 first=int2(baseDepth[p+1].w,baseDepth[p+448].x)-baseDepth[p].x;
    int2 last=int2(baseDepth[p+449].w-baseDepth[p+448].x,
                    baseDepth[p+449].w-baseDepth[p+1].w);
    int2 center=int2(baseDepth[p+193].w-baseDepth[p+192].x,
                      baseDepth[p+448].w-baseDepth[p].w);
#if FIT == 5
    int2 a=int2(baseDepth[p+65].w-baseDepth[p+64].x,
                baseDepth[p+448].y-baseDepth[p].y);
    int2 b=int2(baseDepth[p+321].w-baseDepth[p+320].x,
                baseDepth[p+449].y-baseDepth[p+1].y);
    return int2(medianFive(first.x,last.x,a.x,b.x,center.x),
                medianFive(first.y,last.y,a.y,b.y,center.y));
#else
    return int2(med(first.x,last.x,center.x),med(first.y,last.y,center.y));
#endif
}
int roundSlope(int numerator){
    int q=(abs(numerator)+48)/96;
    return numerator<0 ? -q:q;
}

[shader("compute")] [numthreads(128,1,1)]
void construct(uint3 t:SV_DispatchThreadID){
    uint i=t.x,s=slot(i,4),p=tile(i);
#if FIT == 7
    // The first receiver is already a required input. No future frames.
    uint r=slot(i,3);
    int2 slope=7*int2(receivers[r+32], receivers[r+64]);
#elif FIT == 6
    int2 num=0;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll]for(int j=0;j<2;j++){
            int4 row=baseDepth[p+64*y+j];
            [ForceUnroll]for(int k=0;k<4;k++)
                num+=row[k]*(int2(4*j+k,y)*2-7);
        }
    }
    int2 slope=int2(roundSlope(num.x),roundSlope(num.y));
#else
    int2 slope=estimate(p);
#endif
#if FIT == 4
    int2 other=int2(baseDepth[p+1].w,baseDepth[p+448].x)-baseDepth[p].x;
    int lo2=0x7fffffff,hi2=-0x7fffffff;
#endif
    int lo=0x7fffffff,hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll]for(int j=0;j<2;j++){
            int4 data=7*baseDepth[p+y*64+j];
            int4 x=int4(0,1,2,3)+4*j;
            int4 err=data-x*slope.x-y*slope.y;
            [ForceUnroll]for(int k=0;k<4;k++){
                lo=min(lo,err[k]);hi=max(hi,err[k]);
#if FIT == 4
                int z=data[k]-x[k]*other.x-y*other.y;
                lo2=min(lo2,z);hi2=max(hi2,z);
#endif
            }
        }
    }
#if FIT == 4
    if(hi2-lo2<hi-lo){lo=lo2;hi=hi2;slope=other;}
#endif
    summary[s]=lo;summary[s+32]=hi;
    summary[s+64]=slope.x;summary[s+96]=slope.y;
}
