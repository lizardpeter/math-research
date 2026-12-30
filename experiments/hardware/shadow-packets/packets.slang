// A tile contains 64 signed depth values. A packet interleaves 32 tiles
// in tap-major order so neighboring lanes read neighboring words.
struct Config { uint mask; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<int> depths;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(2,0)]] RWStructuredBuffer<int> bounds;
[[vk::binding(3,0)]] RWStructuredBuffer<int> results;
[[vk::binding(4,0)]] StructuredBuffer<int4> wideDepth;
uint address(uint tile,uint fields) {return (tile & ~31u)*fields+(tile&31u);}
int3 receiver(uint q) {
    uint r=address(q,3);
    return int3(receivers[r],receivers[r+32],receivers[r+64]);
}

void build<let PLANE:bool,let WIDE:bool>(uint id) {
    uint a=address(id,64), b=PLANE?address(id,4):4*(cfg.mask+1)+address(id,2);
    uint w=address(id,16);
    int dx=0,dy=0;
    if(WIDE) {
        dx=wideDepth[w+32].w-wideDepth[w].x;
        dy=wideDepth[w+14*32].x-wideDepth[w].x;
    } else if(PLANE) {
        dx=depths[a+7*32]-depths[a];
        dy=depths[a+56*32]-depths[a];
    }
    int lo=0x7fffffff,hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++) {
        [ForceUnroll] for(int x=0;x<8;x++) {
            int s=WIDE?wideDepth[w+32*(y*2+x/4)][x%4]:depths[a+32*(y*8+x)];
            int v=PLANE?7*s-dx*x-dy*y:s;
            lo=min(lo,v);
            hi=max(hi,v);
        }
    }
    bounds[b]=lo;
    bounds[b+32]=hi;
    if(PLANE) {
        bounds[b+64]=dx;
        bounds[b+96]=dy;
    }
}

int classify<let PLANE:bool>(uint id, int3 r) {
    uint b=PLANE?address(id,4):4*(cfg.mask+1)+address(id,2);
    int scale=PLANE?7:1;
    int sx=(PLANE?bounds[b+64]:0)-scale*r.y;
    int sy=(PLANE?bounds[b+96]:0)-scale*r.z;
    int low=bounds[b]-scale*r.x+7*(min(0,sx)+min(0,sy));
    int high=bounds[b+32]-scale*r.x+7*(max(0,sx)+max(0,sy));
    return low>=0?64:high<0?0:-1;
}

int countRow(uint base,int start,int dx) {
    int count=0;
    [ForceUnroll] for(int x=0;x<8;x++) count+=int(depths[base+32*x]>=start+x*dx);
    return count;
}

void shade<let METHOD:int,let FULL:bool>(uint q) {
    uint tile=q&cfg.mask;
    int3 r=receiver(q);
    if(METHOD!=0) {
        int answer=classify<METHOD==2>(tile,r);
        if(answer>=0) {
            results[q]=answer;
            return;
        }
    }
    uint a=address(tile,64);
    int hits=0;
    if(FULL) {
        [ForceUnroll] for(int y=0;y<8;y++) hits+=countRow(a+y*256,r.x+r.z*y,r.y);
    } else {
        [loop] for(int y=0;y<8;y++) hits+=countRow(a+y*256,r.x+r.z*y,r.y);
    }
    results[q]=hits;
}

// A separate diagnostic dispatch observes subgroup membership and fallback
// counts. Its ballot and output are absent from every timed pipeline.
[shader("compute")] [numthreads(128,1,1)]
void census(uint3 tid:SV_DispatchThreadID) {
    uint q=tid.x;
    int unknown=int(classify<true>(q&cfg.mask,receiver(q))<0);
    uint n=WaveActiveCountBits(unknown!=0);
    results[q]=int(WaveGetLaneCount()*65536+n*2)+unknown;
}
[shader("compute")] [numthreads(128,1,1)]
void buildPlane(uint3 t:SV_DispatchThreadID){build<true,false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void buildRange(uint3 t:SV_DispatchThreadID){build<false,false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void direct(uint3 t:SV_DispatchThreadID){shade<0,false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void full(uint3 t:SV_DispatchThreadID){shade<0,true>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void rangeTest(uint3 t:SV_DispatchThreadID){shade<1,false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void plane(uint3 t:SV_DispatchThreadID){shade<2,false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void fullPlane(uint3 t:SV_DispatchThreadID){shade<2,true>(t.x);}

// Keep four successive taps from one tile together in each 16-byte load.
void fourTaps<let PLANE:bool>(uint q) {
    uint id=q&cfg.mask;
    int3 r=receiver(q);
    if(PLANE) {
        int answer=classify<true>(id,r);
        if(answer>=0){results[q]=answer; return;}
    }
    uint a=address(id,16);
    int4 hits=0;
    [loop] for(int y=0;y<8;y++) {
        int4 ref=r.x+y*r.z+int4(0,1,2,3)*r.y;
        hits+=int4(wideDepth[a+64*y]>=ref);
        hits+=int4(wideDepth[a+64*y+32]>=ref+4*r.y);
    }
    results[q]=hits.x+hits.y+hits.z+hits.w;
}
[shader("compute")] [numthreads(128,1,1)]
void wide(uint3 t:SV_DispatchThreadID){fourTaps<false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void widePlane(uint3 t:SV_DispatchThreadID){fourTaps<true>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void buildWide(uint3 t:SV_DispatchThreadID){build<true,true>(t.x);}
