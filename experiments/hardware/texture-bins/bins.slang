// Input occupies 4*N words. The caller index for each destination follows it.
[[vk::binding(0,0)]] RWStructuredBuffer<uint> records;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> histogram;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> ranks;
#ifndef FINE
#define FINE 0
#endif
#ifndef SECOND
#define SECOND 0
#endif
static const uint N=131072;
static const uint side=2048>>SHIFT;
static const uint perThread=side*side/256;

uint key(uint id){
    uint x=(records[4*id]&65535)>>SHIFT;
    uint y=(records[4*id+1]&65535)>>SHIFT;
    return x+side*y;
}

[shader("compute")] [numthreads(128,1,1)]
void countCells(uint3 tid:SV_DispatchThreadID){
    uint old=0;
#if KEEP == 2
    uint k=key(tid.x);
    bool same=k==WaveReadLaneFirst(k);
    uint n=WaveActiveCountBits(same);
    uint offset=WavePrefixCountBits(same);
    if(!same || WaveIsFirstLane())
        InterlockedAdd(histogram[k],same ? n : 1,old);
    uint base=WaveReadLaneFirst(old);
    if(same) old=base+offset;
#else
    InterlockedAdd(histogram[key(tid.x)],1,old);
#endif
#if KEEP
    ranks[tid.x]=old;
#endif
}

// One group. Each thread scans a contiguous run, then adds the prefix
// of all preceding runs. There are 256, 1024 or 4096 cells in total.
groupshared uint scanData[256];
[shader("compute")] [numthreads(256,1,1)]
void offsets(uint3 tid:SV_DispatchThreadID){
    uint i=tid.x;
    uint local[perThread];
    uint sum=0;
    [ForceUnroll] for(uint j=0;j<perThread;j++){
        local[j]=sum;
        sum+=histogram[i*perThread+j];
    }
    uint acc=sum;
    scanData[i]=acc;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for(uint step=1;step<256;step*=2) {
        if(i>=step) acc+=scanData[i-step];
        GroupMemoryBarrierWithGroupSync();
        scanData[i]=acc;
        GroupMemoryBarrierWithGroupSync();
    }
    [ForceUnroll] for(uint j=0;j<perThread;j++)
        histogram[i*perThread+j]=acc-sum+local[j];
}

[shader("compute")] [numthreads(128,1,1)]
void place(uint3 tid:SV_DispatchThreadID){
    uint id=tid.x,k=key(id);
    uint dest;
#if KEEP
    dest=histogram[k]+ranks[id];
#else
    InterlockedAdd(histogram[k],1,dest);
#endif
#if FINE
    dest+=histogram[side*side+(k>>8)];
#endif
    records[4*N+dest]=id;
}
// Fine mode scans blocks of 256 in parallel, then scans up to 256 totals.
// Placement adds the two offsets. All threads reach every group barrier.
[shader("compute")] [numthreads(256,1,1)]
void scanBlocks(uint3 tid:SV_DispatchThreadID) {
    uint k=tid.x,i=k&255;
    uint total=side*side;
    uint base=total/256;
#if SECOND
    uint value=0;
    if(i<base) value=histogram[total+i];
#else
    uint value=histogram[k];
#endif
    uint acc=value;
    scanData[i]=acc;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll] for(uint step=1;step<256;step*=2){
        if(i>=step) acc+=scanData[i-step];
        GroupMemoryBarrierWithGroupSync();
        scanData[i]=acc;
        GroupMemoryBarrierWithGroupSync();
    }
#if SECOND
    if(i<base) histogram[total+i]=acc-value;
#else
    histogram[k]=acc-value;
    if(i==255) histogram[total+(k>>8)]=acc;
#endif
}
