// Each tile's current depth is either the base surface or a foreground
// surface shifted towards the light. A one-bit state controls all 64 taps.
// Preceding and current states are accessible in a GPU-resident stream.
[[vk::binding(0,0)]] StructuredBuffer<int4> source;
[[vk::binding(1,0)]] StructuredBuffer<int> inputs;
[[vk::binding(2,0)]] RWStructuredBuffer<int> summary;
[[vk::binding(3,0)]] RWStructuredBuffer<int> output;
[[vk::binding(4,0)]] RWStructuredBuffer<int4> depth;

static const uint N = 131072;
static const uint FLAGS = 3 * 8 * N;

uint addr(uint i, uint fields) {
    return (i & ~31u)*fields + (i & 31u);
}

int3 receiver(uint q) {
    uint a = addr(q,3);
    return int3(inputs[a],inputs[a+32],inputs[a+64]);
}

int classify(uint id, int3 r) {
    uint b = addr(id,4);
    int sx = summary[b+64] - 7*r.y;
    int sy = summary[b+96] - 7*r.z;
    int lo = summary[b] - 7*r.x + 7*(min(0,sx)+min(0,sy));
    int hi = summary[b+32] - 7*r.x + 7*(max(0,sx)+max(0,sy));
    return lo >= 0 ? 64 : hi < 0 ? 0 : -1;
}

int4 surface(uint pos, int y, int state) {
    return source[pos] - state*(int4(24,25,24,25) + (y & 1));
}

// Two vectors make up one row. Changed tiles are written back to the map.
// If requested, compute an exact plane summary or an immediate query as well.
void visit<let WRITE:bool,let PROVE:bool,let COUNT:bool>(uint q, int state, int3 r) {
    uint id = q & (N-1);
    uint a = (id & ~31u)*16 + (id & 31u)*2;
    int dx = 0, dy = 0;
    if (PROVE) {
        int v0 = WRITE ? surface(a,0,state).x : depth[a].x;
        dx = (WRITE ? surface(a+1,0,state).w : depth[a+1].w) - v0;
        dy = (WRITE ? surface(a+14*32,7,state).x : depth[a+14*32].x) - v0;
    }
    int lo = 0x7fffffff, hi = -0x7fffffff;
    int4 hits = 0;
    [loop] for (int y=0;y<8;++y) {
        [ForceUnroll] for (int j=0;j<2;++j) {
            uint pos = a+64*y+j;
            int4 v = WRITE ? surface(pos,y,state) : depth[pos];
            if (WRITE) depth[pos] = v;
            int4 x = 4*j+int4(0,1,2,3);
            if (PROVE) {
                int4 residual = 7*v - x*dx - y*dy;
                [ForceUnroll] for (int k=0;k<4;++k) {
                    lo = min(lo,residual[k]);
                    hi = max(hi,residual[k]);
                }
            }
            if (COUNT) hits += int4(v >= r.x + x*r.y + y*r.z);
        }
    }
    if (PROVE) {
        uint b = addr(id,4);
        summary[b] = lo;
        summary[b+32] = hi;
        summary[b+64] = dx;
        summary[b+96] = dy;
    }
    if (COUNT) output[q] = hits.x+hits.y+hits.z+hits.w;
}

bool changed(uint q) {
    if (q < N) return true;
    return inputs[FLAGS+q] != inputs[FLAGS+q-N];
}

[shader("compute")] [numthreads(128,1,1)]
void updateMap(uint3 t:SV_DispatchThreadID) {
    uint q = t.x;
    if (changed(q)) visit<true,false,false>(q,inputs[FLAGS+q],int3(0));
}

[shader("compute")] [numthreads(128,1,1)]
void rebuild(uint3 t:SV_DispatchThreadID) {
    visit<false,true,false>(t.x,0,int3(0));
}

[shader("compute")] [numthreads(128,1,1)]
void repair(uint3 t:SV_DispatchThreadID) {
    if (changed(t.x)) visit<false,true,false>(t.x,0,int3(0));
}

[shader("compute")] [numthreads(128,1,1)]
void updateBoth(uint3 t:SV_DispatchThreadID) {
    uint q = t.x;
    if (changed(q)) visit<true,true,false>(q,inputs[FLAGS+q],int3(0));
}

[shader("compute")] [numthreads(128,1,1)]
void fuseDirect(uint3 t:SV_DispatchThreadID) {
    uint q = t.x;
    int3 r = receiver(q);
    if (changed(q)) visit<true,false,true>(q,inputs[FLAGS+q],r);
    else visit<false,false,true>(q,0,r);
}

[shader("compute")] [numthreads(128,1,1)]
void fuseProof(uint3 t:SV_DispatchThreadID) {
    uint q = t.x;
    int3 r = receiver(q);
    if (changed(q)) {
        visit<true,true,true>(q,inputs[FLAGS+q],r);
    } else {
        int answer = classify(q & (N-1),r);
        if (answer >= 0) output[q] = answer;
        else visit<false,false,true>(q,0,r);
    }
}
