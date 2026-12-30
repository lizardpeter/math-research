// Convert a 32-tile packet from tap-major scalar words to tap-major
// groups of four. Optionally compute the plane summary while reading it.
[[vk::binding(0,0)]] StructuredBuffer<int> source;
[[vk::binding(2,0)]] RWStructuredBuffer<int> summary;
[[vk::binding(4,0)]] RWStructuredBuffer<int4> packed;
uint address(uint id,uint fields){return (id&~31u)*fields+(id&31u);}
void prepare<let FUSE:bool>(uint id) {
    uint a=address(id,64),w=address(id,16);
    int dx=0,dy=0;
    if(FUSE){
        dx=source[a+7*32]-source[a];
        dy=source[a+56*32]-source[a];
    }
    int lo=0x7fffffff, hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++) {
        [ForceUnroll] for(int j=0;j<2;j++) {
            int4 v;
            [ForceUnroll] for(int k=0;k<4;k++){
                int x=4*j+k;
                int s=source[a+32*(8*y+x)];
                v[k]=s;
                if(FUSE) {
                    int r=7*s-dx*x-dy*y;
                    lo=min(lo,r); hi=max(hi,r);
                }
            }
            packed[w+32*(2*y+j)]=v;
        }
    }
    if(FUSE) {
        uint b=address(id,4);
        summary[b]=lo; summary[b+32]=hi;
        summary[b+64]=dx; summary[b+96]=dy;
    }
}
[shader("compute")] [numthreads(128,1,1)]
void packOnly(uint3 t:SV_DispatchThreadID){prepare<false>(t.x);}
[shader("compute")] [numthreads(128,1,1)]
void packBuild(uint3 t:SV_DispatchThreadID){prepare<true>(t.x);}
