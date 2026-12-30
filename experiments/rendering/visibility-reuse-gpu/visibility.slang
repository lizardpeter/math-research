// A moving receiver and hard shadows from a layer of cutouts. All lengths
// in the fixture use 320 grid units per metre. No temporal history.
struct Config { uint count; uint kind; uint phase; uint reserved; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> samples;
[[vk::binding(1,0)]] RWStructuredBuffer<float> result;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> tiles;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> commands;
static const uint width = 2560;
static const uint height = 1440;
static const uint mask8 = 255u;
static const float pitch = 1.0/320.0;
static const float pi = 3.141592653589793;

uint indexOf(uint2 p) { return p.x + p.y * width; }
uint2 emitter(uint i) {
    uint2 p;
    if (cfg.count == 1) p = uint2(1280,720);
    else if (cfg.count == 2) p = uint2(768 + 1024*i,720);
    else if (cfg.count == 4) p = uint2(768 + 1024*(i&1),432 + 576*(i>>1));
    else p = uint2(512 + 512*(i&3),432 + 576*(i>>2));
    return p + uint2(cfg.phase * 2, cfg.phase);
}

uint layerAt(uint2 p) {
    int x = int(p.x) - 5*int(cfg.phase);
    int y = int(p.y);
    if (cfg.kind == 2 || (cfg.kind == 5 && p.x < 110*cfg.phase)) {
        // Discontinuous near-depth stress case with eight narrow steps.
        return 1u + (((p.x + 4*cfg.phase)/3 + p.y/5)&7u);
    }
    int2 delta = int2(x - 755, y - 798);
    bool disc = delta.x*delta.x + delta.y*delta.y < 287*287;
    bool slab = x > 1467 && x < 1985 && y + (x - 1467)/3 > 434 && y < 1185;
    bool brace = abs(2*x - 3*y - 178) < 31;
    return brace ? 8u : disc ? 6u : slab ? 3u : 0u;
}

bool openAt(uint2 p) {
    uint u = p.x + 4096 + cfg.phase*7, v = p.y + 2048 - cfg.phase*3;
    if (cfg.kind == 3) return ((u+v/3)%53u)<5u; // narrow openings
    if (cfg.kind == 1) return ((u+v/4)%29u)<18u && ((v+u/7)%41u)<35u;
    return (u+v/4)%431u >= 71u && (v+u/8)%349u >= 44u;
}

// Q20 reciprocals, rounded to nearest. See bench.py for an exhaustive check
// of the signed projection, including the additive bias before the floor.
static const int factors[9]={196608,206277,216947,228780,241979,256794,273542,292626,314573};
uint makeInput<let FAST:bool>(uint2 p) {
    uint layer=layerAt(p);
    uint gap=1280-60*layer;
    uint mask=0;
    int gain=factors[layer];
    [loop] for(uint i=0;i<cfg.count;i++) {
        // Exact center-ray intersection with the blocker plane at z=800.
        uint2 light=emitter(i);
        uint2 q;
        if(FAST) {
            int2 z=2*(int2(p)-int2(light))+1;
            q=uint2(int2(light)+((z*gain+8192)>>20));
        } else q=((2*p+1)*480+2*light*(gap-480))/(2*gap);
        if(openAt(q)) mask|=1u<<i;
    }
    uint h=indexOf(p)*747796405u+2891336453u;
    h=((h>>((h>>28u)+4u))^h)*277803737u;
    h^=h>>22u;
    return (h&65535u)|(mask<<16u)|(layer<<24u);
}
[shader("compute")] [numthreads(16,8,1)]
void generate(uint3 tid:SV_DispatchThreadID) {
    samples[indexOf(tid.xy)]=makeInput<false>(tid.xy);
}
[shader("compute")] [numthreads(16,8,1)]
void quick(uint3 tid:SV_DispatchThreadID) {
    samples[indexOf(tid.xy)]=makeInput<true>(tid.xy);
}

float3 normalFrom(uint item) {
    return normalize(float3((float2(item&255,(item>>8)&255)-127.5)*(.15/127.5),1));
}

// Same preclassified edge approximation for every implementation.
float3 edge(float3 a, float3 b) {
    float z=1-dot(a,b);
    float k=mad(mad(mad(0.010194059f,z,0.021132188f),z,0.053053882f),z,0.15915494f);
    return cross(a,b)*k;
}
float3 panel(uint i, uint2 p, uint layer) {
    float2 d=(float2(emitter(i))-float2(p)-.5)*pitch;
    float gap=float(1280u-60u*layer)*pitch;
    float3 a=normalize(float3(d+float2(-.5,-.2),gap));
    float3 b=normalize(float3(d+float2( .5,-.2),gap));
    float3 c=normalize(float3(d+float2( .5, .2),gap));
    float3 f=normalize(float3(d+float2(-.5, .2),gap));
    return (edge(a,b)+edge(b,c)+edge(c,f)+edge(f,a))*pi;
}
float3 sumBits(uint mask, uint2 p, uint layer) {
    float3 total=0;
    [loop] while(mask!=0) {
        uint i=uint(firstbitlow(mask));
        total+=panel(i,p,layer);
        mask&=mask-1u;
    }
    return total;
}
uint seen(uint item){ return (item>>16)&mask8; }
uint layerOf(uint item){ return item>>24; }
uint2 corner(uint n){ return uint2(n&1,n>>1)*7; }
float3 blend(float3 a,float3 b,float3 c,float3 d,float2 uv) {
    return lerp(lerp(a,b,uv.x),lerp(c,d,uv.x),uv.y);
}
void store(uint2 p,uint item,float3 total) {
    result[indexOf(p)]=dot(total,normalFrom(item));
}

[shader("compute")] [numthreads(16,8,1)]
void fused(uint3 tid:SV_DispatchThreadID) {
    uint item=makeInput<true>(tid.xy);
    store(tid.xy,item,sumBits(seen(item),tid.xy,layerOf(item)));
}
[shader("compute")] [numthreads(16,8,1)]
void direct(uint3 tid:SV_DispatchThreadID) {
    uint item=samples[indexOf(tid.xy)];
    store(tid.xy,item,sumBits(seen(item),tid.xy,layerOf(item)));
}
[shader("compute")] [numthreads(16,8,1)]
void scan(uint3 tid:SV_DispatchThreadID) {
    uint item=samples[indexOf(tid.xy)];
    float3 total=0;
    [loop] for(uint i=0;i<cfg.count;++i)
        if((seen(item)&(1u<<i))!=0) total+=panel(i,tid.xy,layerOf(item));
    store(tid.xy,item,total);
}

// Four independent corner evaluations using a single representative mask
// and depth. The corner receiver can be virtual. Visibility is never filtered.
void writeAnchor(uint2 pixel) {
    uint2 cell=pixel>>1;
    uint2 local=pixel&1u;
    uint2 base=cell*8;
    uint item=samples[indexOf(base+uint2(3,3))];
    uint addr=(cell.y*(width/8)+cell.x)*4+local.x+2*local.y;
    tiles[addr]=float4(sumBits(seen(item),base+local*7,layerOf(item)),float(item>>16));
}
[shader("compute")] [numthreads(16,8,1)]
void anchors(uint3 tid:SV_DispatchThreadID) {writeAnchor(tid.xy);}

void finish<let DELTA:bool>(uint2 p) {
    uint item=samples[indexOf(p)], m=seen(item);
    if(m==0){result[indexOf(p)]=0; return;}
    uint addr=((p.y>>3)*(width/8)+(p.x>>3))*4;
    float4 first=tiles[addr];
    uint refKey=uint(first.w);
    uint changed=m^(refKey&mask8);
    uint layer=layerOf(item);
    float3 net;
    if(layer!=(refKey>>8) || (!DELTA && changed!=0)) {
        net=sumBits(m,p,layer);
    } else {
        net=blend(first.xyz,tiles[addr+1].xyz,tiles[addr+2].xyz,tiles[addr+3].xyz,float2(p&7u)/7.0);
        if(DELTA) {
            [loop] while(changed!=0) {
                uint i=uint(firstbitlow(changed));
                float sign=(m&(1u<<i))!=0 ? 1.0 : -1.0;
                net+=sign*panel(i,p,layer);
                changed&=changed-1u;
            }
        }
    }
    store(p,item,net);
}
[shader("compute")] [numthreads(16,8,1)]
void reject(uint3 tid:SV_DispatchThreadID){ finish<false>(tid.xy); }
[shader("compute")] [numthreads(16,8,1)]
void repair(uint3 tid:SV_DispatchThreadID){ finish<true>(tid.xy); }

// One 8x8 group evaluates four corners for each of eight lights on the
// first two depth layers present. Other depths take the direct path.
groupshared uint depthBits;
groupshared float3 basis[64];
void shadeCached(uint2 p,uint lane,uint item) {
    uint m=seen(item), layer=layerOf(item);
    if(lane==0) depthBits=0;
    GroupMemoryBarrierWithGroupSync();
    if(m!=0) InterlockedOr(depthBits,1u<<layer);
    GroupMemoryBarrierWithGroupSync();
    uint layers=depthBits;
    uint first=uint(firstbitlow(layers));
    uint next=uint(firstbitlow(layers&(layers-1u)));
    uint tableLayer=(lane<32) ? first : next;
    uint light=(lane>>2)&7u;
    if(tableLayer<9 && light<cfg.count) {
        basis[lane]=panel(light,(p&~7u)+corner(lane&3u),tableLayer);
    }
    GroupMemoryBarrierWithGroupSync();
    float3 total=0;
    if(layer==first || layer==next) {
        uint start=layer==first ? 0u : 32u;
        float2 uv=float2(p&7u)/7.0;
        [loop] while(m!=0) {
            uint loc=start+4*uint(firstbitlow(m));
            total+=blend(basis[loc],basis[loc+1],basis[loc+2],basis[loc+3],uv);
            m&=m-1u;
        }
    } else total=sumBits(m,p,layer);
    store(p,item,total);
}
[shader("compute")] [numthreads(8,8,1)]
void perLight(uint3 tid:SV_DispatchThreadID, uint lane:SV_GroupIndex) {
    shadeCached(tid.xy,lane,samples[indexOf(tid.xy)]);
}
[shader("compute")] [numthreads(8,8,1)]
void cached(uint3 tid:SV_DispatchThreadID, uint lane:SV_GroupIndex) {
    shadeCached(tid.xy,lane,makeInput<true>(tid.xy));
}

// Sample the current image only. Each vote packs a light count (12 bits)
// and two mismatch counts (10 bits each). No carry between the three sums.
uint mixIndex(uint lane) {
    uint h=lane*2654435761u + 1013904223u;
    return h^(h>>16);
}
uint probe(uint2 base,uint h) {
    uint item=makeInput<true>(base+uint2((h>>16)&7u,(h>>24)&7u));
    uint anchor=makeInput<true>(base+uint2(3,3));
    return countbits(seen(item)) + (uint(seen(item)!=seen(anchor))<<12)
              + (uint(layerOf(item)!=layerOf(anchor))<<22);
}
uint classify(uint stats) {
    uint lit=stats&4095u, edits=(stats>>12)&1023u, depth=stats>>22;
    if(cfg.count==1 || lit<288 || depth>48) return 0;
    return cfg.count>=6 && edits>=80 ? 2 : 1;
}
groupshared uint votes;
[shader("compute")] [numthreads(256,1,1)]
void choose(uint lane:SV_GroupIndex) {
    if(lane==0) votes=0;
    GroupMemoryBarrierWithGroupSync();
    uint h=mixIndex(lane);
    uint tile=h%((width/8)*(height/8));
    uint2 base=8*uint2(tile%(width/8),tile/(width/8));
    InterlockedAdd(votes,probe(base,h));
    GroupMemoryBarrierWithGroupSync();
    if(lane!=0) return;
    uint mode=classify(votes);
    bool plain=mode==0,share=mode==1,cache=mode==2;
    commands[0]=plain?width/16:0; commands[1]=height/8; commands[2]=1;
    commands[3]=share?width/64:0; commands[4]=height/32; commands[5]=1;
    commands[6]=share?width/16:0; commands[7]=height/8; commands[8]=1;
    commands[9]=cache?width/8:0; commands[10]=height/8; commands[11]=1;
}

// A second policy applies the same thresholds in 90 regions. Store a
// compact list of region IDs after the four indirect dispatch commands.
static const uint regions=90;
groupshared uint localVotes[regions];
groupshared uint counts[3];
uint2 origin(uint region) { return uint2(region%10,region/10)*uint2(256,160); }
[shader("compute")] [numthreads(256,1,1)]
void partition(uint lane:SV_GroupIndex) {
    if(lane<regions) localVotes[lane]=0;
    if(lane<3) counts[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    [loop] for(uint n=lane;n<regions*16;n+=256) {
        uint r=n/16, h=mixIndex(n), tile=h%640;
        uint2 base=origin(r)+8*uint2(tile%32,tile/32);
        InterlockedAdd(localVotes[r],probe(base,h));
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane<regions) {
        uint route=classify(localVotes[lane]*16),slot;
        InterlockedAdd(counts[route],1u,slot);
        commands[12+route*regions+slot]=lane;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane!=0) return;
    commands[0]=16; commands[1]=20; commands[2]=counts[0];
    commands[3]=4;  commands[4]=5;  commands[5]=counts[1];
    commands[6]=16; commands[7]=20; commands[8]=counts[1];
    commands[9]=32; commands[10]=20;commands[11]=counts[2];
}
uint2 offset(uint index,uint route) {return origin(commands[12+route*regions+index]);}
[shader("compute")] [numthreads(16,8,1)]
void regionFused(uint3 tid:SV_DispatchThreadID) {
    uint2 p=tid.xy+offset(tid.z,0);
    uint item=makeInput<true>(p);
    store(p,item,sumBits(seen(item),p,layerOf(item)));
}
[shader("compute")] [numthreads(16,8,1)]
void regionQuick(uint3 tid:SV_DispatchThreadID) {
    uint2 p=tid.xy+offset(tid.z,1);
    samples[indexOf(p)]=makeInput<true>(p);
}
[shader("compute")] [numthreads(16,8,1)]
void regionAnchors(uint3 tid:SV_DispatchThreadID) {
    writeAnchor(tid.xy+offset(tid.z,1)/4);
}
[shader("compute")] [numthreads(16,8,1)]
void regionRepair(uint3 tid:SV_DispatchThreadID) {
    finish<true>(tid.xy+offset(tid.z,1));
}
[shader("compute")] [numthreads(8,8,1)]
void regionCached(uint3 tid:SV_DispatchThreadID, uint lane:SV_GroupIndex) {
    uint2 p=tid.xy+offset(tid.z,2);
    shadeCached(p,lane,makeInput<true>(p));
}
