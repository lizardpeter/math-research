// Eight frames of 256 x 256 stable sample IDs. Light coordinates are
// exact multiples of 1/4096. Groups have independent visibility bits.
struct Config { uint bits; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint2> surface;
[[vk::binding(1,0)]] StructuredBuffer<float4> emitters;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> report;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> image;
[[vk::binding(4,0)]] RWStructuredBuffer<uint4> history;
static const uint P = 65536;
static const uint K = LIGHTS/4;

int2 coords(uint key) {
    return int2(key&65535, key>>16) - 32768;
}

struct Field {
    float3 value;
    float3 dx;
    float3 dy;
};

Field evaluate(float2 p, uint first, bool derivatives) {
    Field f = (Field)0;
#if MODE == 0
    [loop]
#else
    [ForceUnroll]
#endif
    for(uint k=0; k<K; k++) {
        float4 l = emitters[first+k];
        float2 d = p - l.xy;
        float w = 1.0f/(1.0f + dot(d,d));
        float3 rgb = float3(l.zw,1.0f)*w;
        f.value += rgb;
        if(derivatives) {
            float3 slope = rgb*(-2.0f*w);
            f.dx += slope*d.x;
            f.dy += slope*d.y;
        }
    }
    f.value *= 1.0f/K;
    f.dx *= 1.0f/K;
    f.dy *= 1.0f/K;
    return f;
}

Field allLights(float2 p, uint frame, uint mask, bool derivatives) {
    Field total = (Field)0;
    [loop] for(uint group=0; group<4; group++) {
        if((mask & (1u<<group)) != 0) {
            Field g = evaluate(p,frame*LIGHTS+group*K,derivatives);
            total.value += g.value;
            total.dx += g.dx;
            total.dy += g.dy;
        }
    }
    total.value *= 0.25f;
    total.dx *= 0.25f;
    total.dy *= 0.25f;
    return total;
}

uint3 packField(Field f) {
    uint3 a = uint3(round(saturate(f.value)*65535.0f));
    uint3 b = uint3(int3(round(clamp(f.dx,-1.0f,1.0f)*127.0f))+128);
    uint3 c = uint3(int3(round(clamp(f.dy,-1.0f,1.0f)*127.0f))+128);
    return a | (b<<16) | (c<<24);
}

float3 predict(uint3 data, float2 displacement) {
    float3 base = float3(data&65535)*(1.0f/65535.0f);
    float3 dx = float3(int3((data>>16)&255)-128);
    float3 dy = float3(int3(data>>24)-128);
    return base + (dx*displacement.x+dy*displacement.y)*(1.0f/127.0f);
}

void finishSample(uint j, uint material, float3 field, uint refreshed) {
    // Resolve current detail every frame, including the separate sharp term.
    float2 n = (float2(material&255,(material>>8)&255)-128.0f)/128.0f;
    float zz = max(0.0f,1.0f-dot(n,n));
    float albedo = float((material>>16)&255)/255.0f;
    float spec = zz*zz;
    spec *= spec;
    spec *= spec;
    spec *= spec;
    image[j] = float4(field*(sqrt(zz)*albedo) + spec*0.25f, spec);
    if((cfg.bits&256)!=0) report[64+j] = refreshed;
}
