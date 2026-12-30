struct Config { uint count; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint4> source;
[[vk::binding(1,0)]] StructuredBuffer<int4> requests;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> answers;
static const uint M=16384;

[shader("compute")] [numthreads(128,1,1)]
void count(uint3 id:SV_DispatchThreadID) {
    uint q=id.x;
    int4 r[P];
    uint results[P];
    [ForceUnroll] for(int k=0;k<P;k++) {
        r[k]=requests[q+k*M];
        results[k]=0;
    }
    bool common=true;
    [ForceUnroll] for(int k=1;k<P;k++)
        common=common && r[k].x==r[0].x;
#if P>1
    [branch] if(!common) {
        [ForceUnroll] for(int k=0;k<P;k++) {
            uint tileK=uint(r[k].x);
            uint base=(tileK/32)*256+2*(tileK%32);
            uint hits=0;
            [loop] for(int y=0;y<8;y++) {
                uint4 src=source[base+64*(y/2)+y%2];
                [ForceUnroll] for(int x=0;x<8;x++)
                    hits+=uint(int((src[x/2]>>(16*(x%2)))&65535u)>=r[k].y+x*r[k].z+y*r[k].w);
            }
            answers[q+k*M]=hits;
        }
        return;
    }
#endif
    uint tile=uint(r[0].x);
    uint first=(tile/32)*256+2*(tile%32);
    [loop] for(int j=0;j<4;j++) {
        [ForceUnroll] for(int c=0;c<2;c++) {
            uint4 row=source[first+64*j+c];
            [ForceUnroll] for(int x=0;x<8;x++) {
                int value=int((row[x/2]>>(16*(x%2)))&65535u);
                [ForceUnroll] for(int k=0;k<P;k++)
                    results[k]+=uint(value>=r[k].y+x*r[k].z+(2*j+c)*r[k].w);
            }
        }
    }
    [ForceUnroll] for(int k=0;k<P;k++)
        answers[q+k*M]=results[k];
}
