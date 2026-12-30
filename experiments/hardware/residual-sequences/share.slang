// G threads share a tile. Each evaluates P independent receiver planes.
// R is the number of distinct consecutive tiles before the receiver changes.
// Global y selects the first batch, including the final short group.
struct Config { uint mask; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint4> rawDepth;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> results;

[shader("compute")] [numthreads(128,1,1)]
void share(uint3 id:SV_DispatchThreadID) {
    uint tile=(id.x/(R*G))*R+id.x%R;
    uint part=(id.x/R)%G;
    uint n=cfg.mask+1, first=tile+(id.y+part*P)*n;
    int3 plane[P];
    uint hits[P];
    [ForceUnroll] for(int i=0;i<P;i++) {
        uint q=first+i*n;
        uint a=(q&~31u)*3+(q&31u);
        plane[i]=int3(receivers[a],receivers[a+32],receivers[a+64]);
        hits[i]=0;
    }
    uint base=(tile/32)*256+2*(tile%32);
    [loop] for(int pair=0;pair<4;pair++) {
        [ForceUnroll] for(int j=0;j<2;j++) {
            int y=pair*2+j;
            uint4 row=rawDepth[base+64*pair+j];
            [ForceUnroll] for(int x=0;x<8;x++) {
                int value=int((row[x/2]>>(16*(x%2)))&65535u);
                [ForceUnroll] for(int i=0;i<P;i++)
                    hits[i]+=uint(value>=plane[i].x+x*plane[i].y+y*plane[i].z);
            }
        }
    }
    [ForceUnroll] for(int i=0;i<P;i++)
        results[first+i*n]=hits[i];
}
