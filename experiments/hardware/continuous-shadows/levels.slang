// One workgroup reduces 32 x 32 texels. Only the active square is dispatched.
#ifndef DIM
#define DIM 2048
#endif
[[vk::binding(0,1)]] Texture2D<float> atlasImage;
[[vk::binding(2,1)]] SamplerState nearestDepth;
[[vk::binding(1,0)]] RWStructuredBuffer<float2> levels;
[[vk::binding(2,0)]] RWStructuredBuffer<float2> coarse;
groupshared uint smallBits, largeBits;

[shader("compute")] [numthreads(128,1,1)]
void reduce32(uint3 g:SV_GroupID,uint lane:SV_GroupIndex)
{
    if(lane==0){
        smallBits=asuint(1.0f);
        largeBits=0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 center=g.xy*32+uint2(lane%16,lane/16)*2+1;
    float4 a=atlasImage.GatherRed(nearestDepth,float2(center)/DIM);
    float4 b=atlasImage.GatherRed(nearestDepth,float2(center+uint2(0,16))/DIM);
    float4 l=min(a,b), h=max(a,b);
    float x=WaveActiveMin(min(min(l.x,l.y),min(l.z,l.w)));
    float y=WaveActiveMax(max(max(h.x,h.y),max(h.z,h.w)));
    if(WaveIsFirstLane()){
        InterlockedMin(smallBits,asuint(x));
        InterlockedMax(largeBits,asuint(y));
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) levels[g.y*(DIM/32)+g.x]=float2(asfloat(smallBits),asfloat(largeBits));
}

[shader("compute")] [numthreads(4,4,1)]
void reduce128(uint3 id:SV_DispatchThreadID)
{
    uint start=4*(id.x+id.y*(DIM/32));
    float2 box=float2(1,0);
    [ForceUnroll] for(uint y=0;y<4;++y)
        [ForceUnroll] for(uint x=0;x<4;++x){
            float2 b=levels[start+x+y*(DIM/32)];
            box=float2(min(box.x,b.x),max(box.y,b.y));
        }
    coarse[id.x+id.y*(DIM/128)]=box;
}
