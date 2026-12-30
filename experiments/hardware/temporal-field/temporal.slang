#include "lighting.slang"

[shader("compute")] [numthreads(128,1,1)]
void shade(uint3 tid: SV_DispatchThreadID) {
    uint i = tid.x, t = cfg.bits&7, j = t*P+i;
    uint2 item = surface[j];
    uint visible = (item.y>>24)&15;
    int2 p = coords(item.x);
    float2 position = float2(p)/4096.0f;
#if MODE >= 2
    bool valid = t!=0 && (cfg.bits&16)==0 && (item.y>>31)==0;
    if(valid && (((item.y ^ surface[max(j,P)-P].y)>>24)&15)==0) {
        uint4 anchor = history[i];
        int2 delta = p-coords(anchor.x);
        int d2 = delta.x*delta.x+delta.y*delta.y;
        if(d2 <= (MODE==2 ? 9 : 110*110)) {
            float2 d = float2(delta)/4096.0f;
#if MODE == 2
            float3 v = asfloat(anchor.yzw);
#elif MODE == 3
            float3 v = asfloat(anchor.yzw) + asfloat(history[i+P].xyz)*d.x
                       + asfloat(history[i+2*P].xyz)*d.y;
#else
            float3 v = predict(anchor.yzw,d);
#endif
            finishSample(j,item.y,v,0);
            return;
        }
    }
#endif
    Field f = allLights(position,t,visible,MODE>=3);
#if MODE == 4
    history[i] = uint4(item.x,packField(f));
#elif MODE >= 2
    history[i] = uint4(item.x,asuint(f.value));
#if MODE == 3
    history[i+P] = uint4(asuint(f.dx),0);
    history[i+2*P] = uint4(asuint(f.dy),0);
#endif
#endif
    finishSample(j,item.y,f.value,15);
}
