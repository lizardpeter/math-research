// Original direct and prefit controls, plus tests for one or two receiver slopes.
#include "../receiver-plane/fit.slang"

// POLICY 0 keep first, 1 refresh, 2 uniform, 3 wait for a repeat,
// 4 use both endpoints, 5 add midpoint, 6 add both coordinate roots,
// 7 also use the integer lattice of each comparison.
static const uint stride=PACKED!=0 ? 2u : 4u;
static const bool dual=POLICY>=4;

// A plane contains min residual, max residual, x slope, y slope.
// The compact layout combines a biased residual and a biased slope per word.
int4 readPlane(uint s) {
#if PACKED
    uint2 v=uint2(summary[s],summary[s+32]);
    return int4(int2(v&262143u)-65536,int2(v>>18)-8192);
#else
    return int4(summary[s],summary[s+32],summary[s+64],summary[s+96]);
#endif
}
void storePlane(uint s,int4 v) {
#if PACKED
    uint2 w=uint2(v.xy+65536)|(uint2(v.zw+8192)<<18);
    summary[s]=int(w.x);
    summary[s+32]=int(w.y);
#else
    summary[s]=v.x;
    summary[s+32]=v.y;
    summary[s+64]=v.z;
    summary[s+96]=v.w;
#endif
}

// Test a (possibly scaled) residual interval relative to the current receiver.
// Use >= on the all-pass side, strict < on the none-pass side.
int answer(int4 r,int scale=1) {
    int lower=r.x+7*(min(0,r.z)+min(0,r.w));
    int upper=r.y+7*(max(0,r.z)+max(0,r.w));
    // For an integer difference d, scale*d >= lower > -scale implies d >= 0.
    return lower > -scale ? 64 : upper<0 ? 0 : -1;
}
// Opposite signs give an interior point where a slope difference vanishes.
// Scale by a positive denominator instead of rounding interpolated slopes.
int atRoot(int4 a,int4 b,int p,int q){
    if((p<0&&q>0)||(p>0&&q<0))
        return answer(abs(q)*a+abs(p)*b,POLICY==7 ? abs(p)+abs(q) : 1);
    return -1;
}
int blend(int4 a,int4 b) {
#if POLICY == 5
    return answer(a+b);
#elif POLICY >= 6
    int x=atRoot(a,b,a.z,b.z);
    return x>=0 ? x : atRoot(a,b,a.w,b.w);
#else
    return -1;
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void history(uint3 t:SV_DispatchThreadID) {
    uint q=t.x,id=q&(N-1),s=slot(id,stride),r=slot(q,3);
    uint backup=s+N*stride;
    int3 v=int3(receivers[r],receivers[r+32],receivers[r+64]);
    bool update=true;
#if !FIRST
    int4 offsets=int4(v.x,v.x,v.y,v.z);
    int4 a=readPlane(s)-offsets;
    int solved=answer(a);
    uint stage=1;
    bool different=any(a.zw!=0);
#if POLICY>=4
    [branch] if(solved<0) {
        int4 b=readPlane(backup)-offsets;
        solved=answer(b);
        stage=2;
        different=different&&any(b.zw!=0);
        if(solved<0){
            solved=blend(a,b);
            stage=3;
        }
    }
#endif
    if(solved>=0){
        result[q]=solved+int(AUDIT*stage*128);
        return;
    }
    update=different;
#if POLICY == 0
    update=false;
#elif POLICY == 3
    // The previous receiver remains resident, regardless of its answer.
    uint prev=slot(q-N,3);
    update=update&&receivers[prev+32]==v.y&&receivers[prev+64]==v.z;
#endif
#endif
    uint p=tile(id);
    int total=0,lo=0x7fffffff,hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll] for(int j=0;j<2;j++){
            int4 d=baseDepth[p+y*64+j]-(4*j+int4(0,1,2,3))*v.y-y*v.z;
            [ForceUnroll] for(int k=0;k<4;k++){
                lo=min(lo,d[k]);hi=max(hi,d[k]);
                total+=int(d[k]>=v.x);
            }
        }
    }
#if !FIRST && POLICY==2
    update=update&&(total==0||total==64);
#endif
    if(update){
        int4 next=int4(lo,hi,v.yz);
#if FIRST
        storePlane(s,next);
        if(dual)storePlane(backup,next);
#else
        storePlane(dual?backup:s,next);
#endif
    }
    result[q]=total+int(update)*AUDIT*512;
}
