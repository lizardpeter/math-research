// LIGHTS=8. Mode 0 interpolates across rows, mode 1 down columns,
// mode 2 chooses one direction per 4x4 tile using the current surface.
#include "../curved-reuse/curved.slang"

groupshared uint2 tileInput[128];
groupshared Field anchors[64];
groupshared int heights[64];

#if MODE==2
bool horizontal(uint column) {
    // Two centered differences per axis at (1,1) and (2,2).
    uint a=4*(column>>2)+33, b=a+33;
    int d0=2*int(tileInput[a].x), d1=2*int(tileInput[b].x);
    int dx=abs(int(tileInput[a-1].x+tileInput[a+1].x)-d0)
          +abs(int(tileInput[b-1].x+tileInput[b+1].x)-d1);
    int dy=abs(int(tileInput[a-32].x+tileInput[a+32].x)-d0)
          +abs(int(tileInput[b-32].x+tileInput[b+32].x)-d1);
    return dx<dy;
}

#endif
bool approved(int a, int b, int h, int i) {
    int x=a-h, y=b-h;
    int err=abs((3-i)*x+i*y);
    int u=clamp(x,-2048,2048), v=clamp(y,-2048,2048);
    int moment=(3-i)*u*u+i*v*v+3*2*65536;
    int limit=12369505;
#if TIGHT
    if(max(max(a,b),h)<=49152) limit=24739011;
#endif
    return x==u && y==v && err<=48 && 524288*min(err,48)+5*moment<=limit;
}

[shader("compute")] [numthreads(128,1,1)]
void lines(uint3 group:SV_GroupID, uint lane:SV_GroupIndex) {
    uint2 base=group.xy*uint2(32,4);
#ifdef REGION_ROUTING
    base+=regionStart(2,group.z);
#endif
    uint col=lane&31, band=lane>>5;
    bool across=MODE==0;
#if MODE==2
    tileInput[lane]=surface[(base.y+band)*width+base.x+col];
    GroupMemoryBarrierWithGroupSync();
    across=horizontal(col);
#endif
    uint s=(band<2) ? 3*band : band-1;
    uint2 q=across ? uint2((col&~3u)+s,col&3) : uint2(col,s);
    uint2 px=base+q;
    uint k=px.y*width+px.x;
#if MODE==2
    uint2 item=tileInput[q.y*32+q.x];
#else
    uint2 item=surface[k];
#endif
    float3 p=point(px,item.x), n=normalAt(item.y);
    float3 result=0;
    if(band<2) {
        Field E=evaluate(p);
        anchors[lane]=E;
        heights[lane]=int(item.x);
        result=project(E,n);
    }
    GroupMemoryBarrierWithGroupSync();
    bool reuse=false;
    if(band>=2) {
        reuse=approved(heights[col],heights[col+32],int(item.x),int(s));
        [branch] if(reuse) {
            result=lerp(project(anchors[col],n),project(anchors[col+32],n),float(s)/3.0);
        } else result=directLight(p,n);
    }
    finish(k,p,n,item.y,result,reuse);
}
