// This sample only selects a complete kernel. It never determines a pixel.
#ifndef DIM
#define DIM 2048
#endif
#ifndef SAMPLE_NEAR
#define SAMPLE_NEAR 0.125f
#define SAMPLE_FAR 48.0f
#endif
[[vk::binding(0,0)]] StructuredBuffer<uint4> inputs;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> commands;
[[vk::binding(0,1)]] Texture2D<float> sourceImage;
struct Config78 { uint packed; };
[[vk::push_constant]] ConstantBuffer<Config78> setup;
groupshared uint votes;

[shader("compute")] [numthreads(128,1,1)]
void pilot(uint lane:SV_GroupIndex)
{
    if(lane==0) votes=0;
    GroupMemoryBarrierWithGroupSync();
    uint groups=setup.packed&65535;
    uint i=lane*groups+((367*lane+31)&(groups-1));
    uint4 q=inputs[i];
    int2 p=int2(q.x&65535,q.x>>16);
    int side=int(q.z>>16);
    int2 lo=(p/side)*side;
    float z=asfloat(q.y);
    float scale=asfloat(q.w)*side/(2*z);
    float radius=clamp(3*scale,2.0f,0.08f*side);
    int jump=radius<14.75f ? 24 : 80;
    float low=1,high=0;
    [ForceUnroll] for(int y=-1;y<=1;y++)
        [ForceUnroll] for(int x=-1;x<=1;x++){
            int2 at=clamp(p+int2(x,y)*jump,lo,lo+side-1);
            float d=sourceImage.Load(int3(at,0));
            low=min(low,d);
            high=max(high,d);
        }
    float A=SAMPLE_FAR/(SAMPLE_FAR-SAMPLE_NEAR);
    float L=A*SAMPLE_NEAR;
    float code=A-L/z;
    float estimate=(code-low+0.000008f)*asfloat(q.w)*side/(2*L);
    bool worth=radius<=62.75f && (estimate<=1 || (estimate<13 && high+0.00005f<code));
    uint n=WaveActiveCountBits(worth);
    if(WaveIsFirstLane()) InterlockedAdd(votes,n);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0){
        uint extent=uint(2*side);
        bool useBounds=votes>=72u;
        if((setup.packed>>16)!=0 && groups*128u*8u<extent*extent) useBounds=false;
        commands[0]=useBounds?extent/32:0;  commands[1]=extent/32;  commands[2]=1;
        commands[3]=useBounds?extent/512:0; commands[4]=extent/512; commands[5]=1;
        commands[6]=useBounds?groups:0; commands[7]=1; commands[8]=1;
        commands[9]=useBounds?0:groups; commands[10]=1; commands[11]=1;
        commands[12]=votes;
        commands[13]=uint(useBounds);
        commands[14]=extent;
        commands[15]=groups;
    }
}
