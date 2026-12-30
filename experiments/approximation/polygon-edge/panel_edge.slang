// Isolated research probe for an untransformed polygon edge. No scene bindings.
// Each dispatched thread requires two float4 inputs and one float4 output.
// Inputs must be finite unit directions. Dispatch exactly N/64 workgroups for
// N edges, padded to 64. The candidates take a preclassified buffer.
[[vk::binding(0, 0)]] StructuredBuffer<float4> directions : register(t0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> integrals : register(u1);

// Public LTC reference coefficients. See README for provenance.
float ratio(float t)
{
    float numerator = (t * 0.0145206 + 0.4965155) * t + 0.8543985;
    float denominator = t * (t + 4.1616724) + 3.4175940;
    return numerator / denominator;
}

// Valid only for 0.875 <= x <= 1.0. Do not clamp unrelated inputs into range.
float bounded_factor(float x)
{
    float z = 1.0 - x;
    float q = mad(0.010194059f, z, 0.021132188f);
    q = mad(q, z, 0.053053882f);
    return mad(q, z, 0.15915494f);
}

float general_factor(float x)
{
    float k = ratio(abs(x));
    return x > 0.0 ? k : 0.5 * rsqrt(max(1.0 - x * x, 1.0e-7)) - k;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void reference(uint3 id : SV_DispatchThreadID)
{
    float3 a = directions[2 * id.x].xyz;
    float3 b = directions[2 * id.x + 1].xyz;
    float x = dot(a, b);
    float k = general_factor(x);
    integrals[id.x] = float4(cross(a, b) * k, k);
}

// Control for the effect of knowing the sign alone. Requires x > 0.
[shader("compute")]
[numthreads(64, 1, 1)]
void positive(uint3 id : SV_DispatchThreadID)
{
    float3 a = directions[2 * id.x].xyz;
    float3 b = directions[2 * id.x + 1].xyz;
    float k = ratio(dot(a, b));
    integrals[id.x] = float4(cross(a, b) * k, k);
}

// Requires x in [0.875, 1] after normalization and dot-product rounding.
[shader("compute")]
[numthreads(64, 1, 1)]
void candidate(uint3 id : SV_DispatchThreadID)
{
    float3 a = directions[2 * id.x].xyz;
    float3 b = directions[2 * id.x + 1].xyz;
    float k = bounded_factor(dot(a, b));
    integrals[id.x] = float4(cross(a, b) * k, k);
}

// Compare the preclassified path with a branch in the shader. This can
// retain the cost of the general case even for consistently distant lights.
[shader("compute")]
[numthreads(64, 1, 1)]
void guarded(uint3 id : SV_DispatchThreadID)
{
    float3 a = directions[2 * id.x].xyz;
    float3 b = directions[2 * id.x + 1].xyz;
    float x = dot(a, b);
    float k = (x >= 0.875 && x <= 1.0) ? bounded_factor(x) : general_factor(x);
    integrals[id.x] = float4(cross(a, b) * k, k);
}
