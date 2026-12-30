// Reuse the exact panel code and angular test from study 73.
#define MODE 3
#include "../gloss-bounds/bounds.slang"

groupshared uint words[4];
groupshared uint permutation[128];
groupshared float4 normals[128], viewers[128], positions[128];

uint arrange(uint lane,bool first)
{
    if(lane<4) words[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint block=lane>>5, bit=1u<<(lane&31u);
    if(first) InterlockedOr(words[block],bit);
    GroupMemoryBarrierWithGroupSync();
    uint prefix=countbits(words[block]&(bit-1));
    [ForceUnroll] for(uint k=0;k<3;k++)
        if(k<block) prefix+=countbits(words[k]);
    // Eligible lanes fill from the beginning. The others fill backwards.
    permutation[first ? prefix : 127-(lane-prefix)] = lane;
    GroupMemoryBarrierWithGroupSync();
    return permutation[lane];
}

[shader("compute")]
[numthreads(128,1,1)]
void route(uint3 id:SV_DispatchThreadID, uint lane:SV_GroupIndex)
{
    uint i=id.x;
    float4 config=data[3*count+8];
    float4 nr=data[i], vf=data[count+i];
    float3 pos=data[2*count+i].xyz;
    float gap=data[3*count].z-pos.z;
    bool narrow=config.y<0.02f*gap*gap && config.z>=4;
    bool choose=narrow && nr.w<0.23f;
#if ROUTE >= 2
#if ROUTE >= 4
    normals[lane]=nr;
    viewers[lane]=vf;
    positions[lane]=float4(pos,0);
#endif
    uint key=arrange(lane,choose);
    i=id.x-lane+key;
#if ROUTE >= 4
    nr=normals[key];
    vf=viewers[key];
    pos=positions[key].xyz;
#else
    nr=data[i];
    vf=data[count+i];
    pos=data[2*count+i].xyz;
#endif
    float z=data[3*count].z-pos.z;
    choose=config.y<0.02f*z*z && config.z>=4 && nr.w<0.23f;
#endif
#if ROUTE == 1 || ROUTE == 3 || ROUTE >= 5
    choose=WaveActiveAllTrue(choose);
#endif
    float3 n=normalize(nr.xyz), v=normalize(vf.xyz);
    float nv=dot(n,v), b=nr.w*nr.w;
    b*=b;
    float3 reflection=2*nv*n-v;
    float area=config.x;
    float ceiling=area*b*fresnel(vf.w,0.5f*nv)/(4*pi*nv);
#if ROUTE == 6
    // The first power only decides whether to try. The proof sees all panels.
    // Do this after the last workgroup barrier and before the angular loop.
    [branch] if(data[3*count].w<=0.001f){
        float power=0, nearest=data[3*count].z-pos.z;
        [ForceUnroll] for(uint k=0;k<8;k++){
            float4 light=data[3*count+k];
            nearest=min(nearest,light.z-pos.z);
            power+=light.w;
        }
        if(ceiling*power<=allowance*(b*b*nearest*nearest)){
            outputData[i]=float2(0,255);
            return;
        }
    }
#endif
    float sum=0;
    uint mask=0;
    [loop] for(uint j=0;j<8;++j)
    {
        float4 emitter=data[3*count+j];
        float3 c=emitter.xyz-pos;
        if(choose)
        {
            float d=b+(1-b)*distanceBound(c,reflection,config.y);
            if(ceiling*emitter.w<=(allowance/8)*(d*d*c.z*c.z))
            {
                mask|=1u<<j;
                continue;
            }
        }
        sum+=area*emitter.w*panel(c,n,v,nv,b,vf.w,uint(config.z));
    }
    outputData[i]=float2(sum,float(mask));
}
