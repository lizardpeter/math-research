#include "../shadow-frame/scene.slang"
[shader("vertex")]
float4 vertex(uint id:SV_VulkanVertexID):SV_Position {
    return float4(float2((id<<1)&2,id&2)*2-1,0,1);
}
[shader("fragment")]
float caster(float4 position:SV_Position):SV_Depth {
    int2 p=int2(position.xy);
    return float(ground(p)-heightAt(p,int(cfg.phase>>3),int(cfg.phase&7)))*(1.0/65536);
}

[[vk::binding(0,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(0,1)]] Texture2D<float> field;
[shader("compute")] [numthreads(128,1,1)]
void inspect(uint3 tid:SV_DispatchThreadID) {
    data[tid.x]=uint(65536*field.Load(int3(tid.x&2047,tid.x>>11,0)));
}
