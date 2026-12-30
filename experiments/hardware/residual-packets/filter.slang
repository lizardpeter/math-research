// Exact coverage for four depth widths. Chunk, block and stride are
// independent from the query and proof layouts, both 32 tiles wide.
struct Config { uint mask; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint4> backup;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(2,0)]] StructuredBuffer<int> bounds;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> results;
#if defined(SEQUENCE) && BITS == 16
// In the paid-build study the original array also serves as the backup.
#define depth backup
#else
[[vk::binding(4,0)]] StructuredBuffer<uint4> depth;
#endif

uint addr(uint q,uint n) {return (q&~31u)*n+(q&31u);}

uint load16(uint4 words,int3 r,int y) {
    uint hits=0;
    [ForceUnroll] for(int x=0;x<8;x++)
        hits+=uint(int((words[x/2]>>(16*(x%2)))&65535u)>=r.x+y*r.z+x*r.y);
    return hits;
}

uint resolve(uint tile,int3 r) {
    const uint chunk=CHUNK;
    const uint vectors=chunk*BITS/128;
    const uint strips=64/chunk;
    const uint stride=BLOCK*vectors+PAD;
    uint base=(tile/BLOCK)*strips*stride+(tile%BLOCK)*vectors;
    uint hits=0;
    [loop] for(uint j=0;j<strips;j++) {
#if ORDER == 1
        uint s=strips-1-j;
#elif ORDER == 2
        uint s=(j>>1)+((j&1u)<<1);
#else
        uint s=j;
#endif
        uint row=s*chunk/8;
        uint offset=base+s*stride;
#if BITS == 32
        [ForceUnroll] for(int k=0;k<2;k++) {
            uint4 a=depth[offset+k];
            [ForceUnroll] for(int x=0;x<4;x++)
                hits+=uint(int(a[x])>=r.x+int(row)*r.z+(4*k+x)*r.y);
        }
#elif BITS == 16
        [ForceUnroll] for(int k=0;k<int(vectors);k++)
            hits+=load16(depth[offset+k],r,int(row)+k);
#else
        // The producer stores nonnegative distances above its lower plane.
        // Each 32-bit word contains four bytes or eight nibbles.
        [ForceUnroll] for(int k=0;k<int(vectors);k++) {
            uint4 a=depth[offset+k];
            [ForceUnroll] for(int lane=0;lane<128/BITS;lane++) {
                int tap=k*(128/BITS)+lane;
                int value=int((a[(lane*BITS)/32]>>((lane*BITS)%32))&((1u<<BITS)-1));
                hits+=uint(value>=r.x+(int(row)+tap/8)*r.z+(tap%8)*r.y);
            }
        }
#endif
    }
    return hits;
}

[shader("compute")] [numthreads(128,1,1)]
void filter(uint3 id:SV_DispatchThreadID) {
    uint q=id.x,tile=q&cfg.mask,a=addr(q,3);
    int3 r=int3(receivers[a],receivers[a+32],receivers[a+64]);
#if PROOF
    uint b=addr(tile,4);
    int3 delta=r-int3(bounds[b],bounds[b+64],bounds[b+96]);
    int range=bounds[b+32]-bounds[b];
    int low=delta.x+7*(min(0,delta.y)+min(0,delta.z));
    int high=delta.x+7*(max(0,delta.y)+max(0,delta.z));
    int answer=high<=0 ? 64 : low>range ? 0 : -1;
#ifdef AUDIT
    uint active=WaveActiveCountBits(answer<0);
    uint escape=WaveActiveCountBits(answer<0 && range>15);
    results[q]=(WaveGetLaneCount()<<24)|(escape<<16)|(active<<8)|uint(answer<0);
#else
    if(answer>=0) {
        results[q]=uint(answer);
        return;
    }
#if BITS < 16
    [branch] if(range>=(1<<BITS)) {
        uint hits=0;
        [loop] for(int j=0;j<4;j++) {
#ifdef SEQUENCE
            uint k=(tile/32)*256+(tile%32)*2+64*j;
#else
            uint k=8*tile+2*j;
#endif
            hits+=load16(backup[k],r,2*j);
            hits+=load16(backup[k+1],r,2*j+1);
        }
        results[q]=hits;
        return;
    }
    r=delta;
#endif
#endif
#endif
#ifndef AUDIT
    results[q]=resolve(tile,r);
#endif
}
