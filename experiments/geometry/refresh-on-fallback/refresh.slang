// Include direct, corner-scale query and the earlier anchor build.
// FIT=7, MODE=0 on the direct control, 2 for the other pipelines.
#include "../receiver-plane/fit.slang"

// Ages are implicit. Batch zero has no valid history.
// POLICY 0 builds and answers first, 1 reuses, 2 refreshes on a miss,
// 3 requires a large slope change, 4 requires a uniform fresh answer.
[shader("compute")] [numthreads(128,1,1)]
void track(uint3 t:SV_DispatchThreadID) {
    uint q=t.x,id=q&(N-1),s=slot(id,4),r=slot(q,3);
    int3 v=int3(receivers[r],receivers[r+32],receivers[r+64]);
    bool write=true;
#if POLICY != 0
    int dx=summary[s+64]-v.y,dy=summary[s+96]-v.z;
    int lower=summary[s]-v.x+7*(min(0,dx)+min(0,dy));
    int upper=summary[s+32]-v.x+7*(max(0,dx)+max(0,dy));
    if(lower>=0 || upper<0) {
        result[q]=lower>=0 ? 64:0;
        return;
    }
#if POLICY == 1
    write=false;
#elif POLICY == 2 || POLICY == 4
    write=(dx!=0 || dy!=0);
#else
    write=max(abs(dx),abs(dy))>=3;
#endif
#endif
    uint p=tile(id);
    int total=0,lo=0x7fffffff,hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll]for(int j=0;j<2;j++){
            int4 d=baseDepth[p+y*64+j]-(4*j+int4(0,1,2,3))*v.y-y*v.z;
            [ForceUnroll]for(int k=0;k<4;k++){
                lo=min(lo,d[k]);hi=max(hi,d[k]);
                total+=int(d[k]>=v.x);
            }
        }
    }
#if POLICY == 4
    write=write&&(total==0||total==64);
#endif
    if(write){
        summary[s]=lo;summary[s+32]=hi;
        summary[s+64]=v.y;summary[s+96]=v.z;
    }
#if AUDIT
    result[q]=total+128+int(write)*256;
#else
    result[q]=total;
#endif
}
