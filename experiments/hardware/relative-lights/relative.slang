#include "../temporal-field/lighting.slang"

// Map a nonzero direction onto the quadrant x>0, y>=0. A degenerate pair
// uses the unrotated frame. Every other emitter is still checked.
uint orientation(int2 d) {
    if(d.x>0 && d.y>=0) return 0;
    if(d.y>0 && d.x<=0) return 1;
    if(d.x<0 && d.y<=0) return 2;
    return d.y<0 ? 3 : 0;
}
int2 turn(int2 p, uint q) {
    if(q==1) return int2(p.y,-p.x);
    if(q==2) return -p;
    if(q==3) return int2(-p.y,p.x);
    return p;
}
int2 point(uint i) { return int2(emitters[i].xy*4096.0f); }
uint key(int2 p) { return uint(p.x+32768) | (uint(p.y+32768)<<16); }
groupshared uint changed;

// One workgroup per frame, using the actual emitter records in device memory.
// Bits 0..3 are within-group changes after translation. Bits 4 and 5
// describe a single shared translation and world-space equality, respectively.
// Bits 8..11 include the quarter-turn canonicalization.
[shader("compute")] [numthreads(64,1,1)]
void detect(uint k:SV_GroupIndex) {
    uint t = cfg.bits&7;
    if(k==0) changed = 0;
    GroupMemoryBarrierWithGroupSync();
    uint base = t*64;
    uint old = (t>0 ? t-1 : 0)*64;
    uint part = k/16;
    uint a = base+part*16, b = old+part*16;
    int2 now = point(base+k), then = point(old+k);
    bool color = any(emitters[base+k].zw!=emitters[old+k].zw);
    uint bad = 0;
    if(color || any(now!=then)) bad |= 32;
    if(color || any((now-then)!=(point(base)-point(old)))) bad |= 16;
    int2 u = now-point(a), v = then-point(b);
    if(color || any(u!=v)) bad |= (1u<<part);
    uint q = orientation(point(a+1)-point(a));
    uint r = orientation(point(b+1)-point(b));
    if(color || any(turn(u,q)!=turn(v,r))) bad |= (256u<<part);
    if(bad!=0) InterlockedOr(changed,bad);
    if(k%16==0) report[t*8+1+part] = q;
    GroupMemoryBarrierWithGroupSync();
    if(k==0) report[t*8] = changed;
}

// MODE 2 world, 3 common translation, 4 common with tangent,
// 5 four translations, 6 four tangents, 7 four quarter-turn frames.
[shader("compute")] [numthreads(128,1,1)]
void localShade(uint3 tid:SV_DispatchThreadID) {
    uint i = tid.x, t = cfg.bits&7, j = t*P+i;
    uint2 item = surface[j];
    int2 pos = coords(item.x);
    float2 p = float2(pos)/4096.0f;
    uint mask = (item.y>>24)&15;
    uint prior = (surface[max(j,P)-P].y>>24)&15;
    uint dirty = report[8*t];
    bool valid = t!=0 && (item.y>>31)==0;
#if MODE < 5
    int2 local = pos;
#if MODE != 2
    local -= point(t*64);
#endif
    if(valid && prior==mask && (dirty & (MODE==2 ? 32 : 16))==0) {
        uint4 anchor = history[i];
        int2 d = local-coords(anchor.x);
#if MODE == 4
        if(d.x*d.x+d.y*d.y<=12100) {
            finishSample(j,item.y,predict(anchor.yzw,float2(d)/4096.0f),0);
            return;
        }
#else
        if(all(d==0)) {
            finishSample(j,item.y,asfloat(anchor.yzw),0);
            return;
        }
#endif
    }
    Field total = allLights(p,t,mask,MODE==4);
#if MODE == 4
    history[i] = uint4(key(local),packField(total));
#else
    history[i] = uint4(key(local),asuint(total.value));
#endif
    finishSample(j,item.y,total.value,15);
#else
    float3 sum = 0.0f;
    uint refreshed = 0;
    [loop] for(uint g=0;g<4;g++) {
        uint first = t*64+g*16;
        int2 relative = pos-point(first);
#if MODE == 7
        relative = turn(relative,report[8*t+1+g]);
#endif
        uint bit = 1u<<g;
        uint affected = (MODE==7 ? dirty>>8 : dirty);
        uint slot = i+g*P;
        if(valid && ((affected | (mask^prior)) & bit)==0) {
            uint4 anchor = history[slot];
            int2 d = relative-coords(anchor.x);
#if MODE == 6
            if(d.x*d.x+d.y*d.y<=12100) {
                sum += predict(anchor.yzw,float2(d)/4096.0f);
                continue;
            }
#else
            if(all(d==0)) {
                sum += asfloat(anchor.yzw);
                continue;
            }
#endif
        }
        Field f = (Field)0;
        if((mask&bit)!=0) f = evaluate(p,first,MODE==6);
        refreshed |= bit;
        sum += f.value;
#if MODE == 6
        history[slot] = uint4(key(relative),packField(f));
#else
        history[slot] = uint4(key(relative),asuint(f.value));
#endif
    }
    finishSample(j,item.y,sum*0.25f,refreshed);
#endif
}
