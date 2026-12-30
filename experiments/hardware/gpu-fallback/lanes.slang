// 32-lane subgroup study. Counters and scatter are part of the queued path.
struct Config {uint mask;};
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] RWStructuredBuffer<int> results;
[[vk::binding(1,0)]] StructuredBuffer<int> inputs;
[[vk::binding(2,0)]] StructuredBuffer<int> summary;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> list;
[[vk::binding(4,0)]] StructuredBuffer<int4> depths;

uint slot(uint q,uint k){return (q&~31u)*k+(q&31u);}
uint tile(uint id){return (id&~31u)*16+(id&31u)*2;}
int3 loadReceiver(uint q){
    uint a=slot(q,3);
    return int3(inputs[a],inputs[a+32],inputs[a+64]);
}
int prove(uint id,int3 r){
    uint a=slot(id,4);
    int dx=summary[a+64]-7*r.y,dy=summary[a+96]-7*r.z;
    int lo=summary[a]-7*r.x+7*(min(dx,0)+min(dy,0));
    int hi=summary[a+32]-7*r.x+7*(max(dx,0)+max(dy,0));
    return lo>=0 ? 64 : hi<0 ? 0:-1;
}
int ordinary(uint id,int3 r){
    int total=0;
    uint p=tile(id);
    [loop]for(int base=0;base<8;base+=2){
        [ForceUnroll]for(int j=0;j<2;j++){
            int y=base+j;
            [ForceUnroll]for(int part=0;part<2;part++){
                int4 v=depths[p+y*64+part];
                [ForceUnroll]for(int z=0;z<4;z++)
                    total+=int(v[z]>=r.x+(4*part+z)*r.y+y*r.z);
            }
        }
    }
    return total;
}

void groupEight(uint q,int3 r,bool live){
    uint lane=WaveGetLaneIndex();
    int y=int(lane&7u);
    uint p=tile(q&cfg.mask)+64*y;
    int total=0;
    if(live){
        int4 d0=depths[p],d1=depths[p+1];
        [ForceUnroll]for(int x=0;x<4;x++){
            total+=int(d0[x]>=r.x+x*r.y+y*r.z);
            total+=int(d1[x]>=r.x+(x+4)*r.y+y*r.z);
        }
    }
    total+=WaveReadLaneAt(total,lane^4u);
    total+=WaveReadLaneAt(total,lane^2u);
    total+=WaveReadLaneAt(total,lane^1u);
    if(live && y==0) results[q]=total;
}

void groupFull(uint q,int3 r){
    uint lane=WaveGetLaneIndex();
    int x=int(lane&3u)*2,y=int(lane>>2);
    int4 v=depths[tile(q&cfg.mask)+64*y+(x>>2)];
    int start=r.x+x*r.y+y*r.z;
    int total=int(v[x&2]>=start)+int(v[(x&2)+1]>=start+r.y);
    int sum=WaveActiveSum(total);
    if(lane==0)results[q]=sum;
}

[shader("compute")] [numthreads(GROUP,1,1)]
void mainPass(uint3 tid:SV_DispatchThreadID){
    uint q=tid.x,id=q&cfg.mask;
    int3 r=loadReceiver(q);
#if PATH == 0
    results[q]=ordinary(id,r);
#elif PATH == 1
    int v=prove(id,r);
    if(v<0)v=ordinary(id,r);
    results[q]=v;
#else
    int early=prove(id,r);
    bool hard=early<0;
    uint mask=WaveActiveBallot(hard).x;
    uint n=countbits(mask);
#if PATH == 9
    results[q]=int((WaveGetLaneCount()<<16)|(WaveGetLaneIndex()<<8)|(n<<1)|uint(hard));
#else
    if(!hard)results[q]=early;
    if(n==0)return;
#if PATH == 2 || PATH == 3 || PATH == 8
#if PATH == 8
    if(n==1){
        uint source=firstbitlow(mask);
        groupFull(WaveReadLaneAt(q,source),WaveReadLaneAt(r,source));
        return;
    }
#endif
#if PATH == 2 || PATH == 8
    if(n<=4){
        uint cohort=WaveGetLaneIndex()>>3;
        uint remaining=mask;
        [ForceUnroll]for(uint j=0;j<3;j++)
            if(j<cohort)remaining&=remaining-1;
        uint source=firstbitlow(remaining|0x80000000u);
        uint job=WaveReadLaneAt(q,source);
        int3 target=WaveReadLaneAt(r,source);
        groupEight(job,target,cohort<n);
    }
#else
    if(n==1){
        uint source=firstbitlow(mask);
        groupFull(WaveReadLaneAt(q,source),WaveReadLaneAt(r,source));
    }
#endif
    else if(hard)results[q]=ordinary(id,r);
#else
    uint base=0;
    if(WaveIsFirstLane()){
        InterlockedAdd(list[3],n,base);
        // Two rows of workgroups keep even 32 lanes/query with GROUP=64
        // within 65535 groups in x for this problem size.
        uint gx=((base+n)*LANES+2*GROUP-1)/(2*GROUP);
        InterlockedMax(list[0],gx);
    }
    base=WaveReadLaneFirst(base);
    uint pos=WavePrefixCountBits(hard);
    if(hard)list[32+base+pos]=q;
#endif
#endif
#endif
}

[shader("compute")] [numthreads(GROUP,1,1)]
void consume(uint3 tid:SV_DispatchThreadID){
    uint k=(tid.x+tid.y*list[0]*GROUP)/LANES;
    bool live=k<list[3];
#if LANES == 8
    uint q=live?list[32+k]:0;
    int3 r=live?loadReceiver(q):int3(0);
    groupEight(q,r,live);
#else
    if(!live)return;
    uint q=list[32+k];
    int3 r=loadReceiver(q);
#if LANES == 1
    results[q]=ordinary(q&cfg.mask,r);
#else
    groupFull(q,r);
#endif
#endif
}
