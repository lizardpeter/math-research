// A common 16-bit input, using the best two-row layout from the earlier sweep.
struct Config { uint mask; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint4> rawDepth;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(2,0)]] RWStructuredBuffer<int> bounds;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> results;
[[vk::binding(4,0)]] RWStructuredBuffer<uint4> narrow;

uint addr(uint q,uint n) {return (q&~31u)*n+(q&31u);}
int3 readPlane(uint q) {
    uint a=addr(q,3);
    return int3(receivers[a],receivers[a+32],receivers[a+64]);
}
int tap(uint4 row,int x) {return int((row[x/2]>>(16*(x%2)))&65535);}
uint start(uint tile) {return (tile/32)*256+2*(tile%32);}

#ifdef LANES
// Consecutive batches can share the depth load only when already available.
// A dispatch spanning one batch of threads writes LANES disjoint answers.
[shader("compute")] [numthreads(128,1,1)]
void directGroup(uint3 id:SV_DispatchThreadID) {
    uint tile=id.x&cfg.mask;
    int3 r[LANES];
    uint hits[LANES];
    [ForceUnroll] for(int k=0;k<LANES;k++) {
        r[k]=readPlane(id.x+k*(cfg.mask+1));
        hits[k]=0;
    }
    [loop] for(int pair=0;pair<4;pair++) {
        [ForceUnroll] for(int j=0;j<2;j++) {
            int y=2*pair+j;
            uint4 row=rawDepth[start(tile)+64*pair+j];
            [ForceUnroll] for(int x=0;x<8;x++) {
                int value=tap(row,x);
                [ForceUnroll] for(int k=0;k<LANES;k++)
                    hits[k]+=uint(value>=r[k].x+r[k].y*x+r[k].z*y);
            }
        }
    }
    [ForceUnroll] for(int k=0;k<LANES;k++)
        results[id.x+k*(cfg.mask+1)]=hits[k];
}
#else
// Fit two slopes, enclose all residuals, optionally answer the first query
// and write one narrow tile only when every residual fits.
[shader("compute")] [numthreads(128,1,1)]
void produce(uint3 id:SV_DispatchThreadID) {
    uint tile=id.x, k=start(tile);
    uint4 rows[8];
    [ForceUnroll] for(int y=0;y<8;y++)
        rows[y]=rawDepth[k+64*(y/2)+(y%2)];
    int a=tap(rows[0],0);
    int dx=(tap(rows[0],7)-a)/7;
    int dy=(tap(rows[7],0)-a)/7;
    int lo=2147483647, hi=-2147483647;
#if FUSED
    int3 r=readPlane(tile);
    uint hits=0;
#endif
#if BITS < 16
    int values[64];
#endif
    [ForceUnroll] for(int y=0;y<8;y++) {
        [ForceUnroll] for(int x=0;x<8;x++) {
            int d=tap(rows[y],x);
            int e=d-x*dx-y*dy;
            lo=min(lo,e);
            hi=max(hi,e);
#if FUSED
            hits+=uint(d>=r.x+r.y*x+r.z*y);
#endif
#if BITS < 16
            values[8*y+x]=e;
#endif
        }
    }
    uint b=addr(tile,4);
    bounds[b]=lo;
    bounds[b+32]=hi;
    bounds[b+64]=dx;
    bounds[b+96]=dy;
#if FUSED
    results[tile]=hits;
#endif
#if BITS < 16
    [branch] if(hi-lo>=(1<<BITS)) return;
    const int n=128/BITS;
    [ForceUnroll] for(int j=0;j<64/n;j++) {
        uint4 v=uint4(0);
        [ForceUnroll] for(int i=0;i<n;i++) {
            uint e=uint(values[n*j+i]-lo);
            v[(i*BITS)/32]|=e<<((i*BITS)%32);
        }
        uint p=(tile/32)*(32*64/n)+2*(tile%32)+64*(j/2)+(j%2);
        narrow[p]=v;
    }
#endif
}
#endif
