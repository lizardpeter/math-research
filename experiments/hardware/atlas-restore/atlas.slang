// Each moving octahedron has a known enclosing sphere in light space.
[[vk::push_constant]] ConstantBuffer<float4> sphere;
[shader("vertex")]
float4 caster(uint id : SV_VulkanVertexID) : SV_Position
{
    const float3 rim[4] = { float3(1,0,0), float3(0,1,0), float3(-1,0,0), float3(0,-1,0) };
    uint tri = id / 3;
    float3 point = id % 3 == 0 ? float3(0,0,tri < 4 ? -1.0 : 1.0) : rim[(tri + id % 3) & 3];
    float3 p = sphere.xyz + sphere.w * point;
    // 90 degree square frustum, near 1 and far 32.
    return float4(p.xy, (p.z - 1.0) * (32.0 / 31.0), p.z);
}

[[vk::binding(0,0)]] Texture2D<float> expected;
[[vk::binding(1,0)]] Texture2D<float> actual;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> errors;
[shader("compute")]
[numthreads(8,8,1)]
void compare(uint3 id : SV_DispatchThreadID)
{
    uint a = asuint(expected.Load(int3(id.xy, 0)));
    uint b = asuint(actual.Load(int3(id.xy, 0)));
    if (a != b)
        InterlockedAdd(errors[0], 1);
}
