// The eight-word layout stores a row of one tile in two adjacent int4s.
// Both builders produce the scaled four-word proof used in the previous study.
[[vk::binding(0,0)]] StructuredBuffer<int> source;
[[vk::binding(2,0)]] RWStructuredBuffer<int> summary;
[[vk::binding(4,0)]] RWStructuredBuffer<int4> packed;
uint slot(uint q,uint k){return (q&~31u)*k+(q&31u);}

[shader("compute")] [numthreads(128,1,1)]
void construct(uint3 tid:SV_DispatchThreadID) {
    uint id=tid.x,p=(id&~31u)*16+(id&31u)*2,a=slot(id,64);
#if CONVERT
    int dx=source[a+7*32]-source[a];
    int dy=source[a+56*32]-source[a];
#else
    int dx=packed[p+1].w-packed[p].x;
    int dy=packed[p+448].x-packed[p].x;
#endif
    int lo=0x7fffffff,hi=-0x7fffffff;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll] for(int j=0;j<2;j++){
            uint target=p+64*y+j;
#if CONVERT
            int4 data;
            [ForceUnroll] for(int i=0;i<4;i++)
                data[i]=source[a+32*(y*8+j*4+i)];
            packed[target]=data;
#else
            int4 data=packed[target];
#endif
            [ForceUnroll] for(int i=0;i<4;i++){
                int v=7*data[i]-(j*4+i)*dx-y*dy;
                lo=min(lo,v);hi=max(hi,v);
            }
        }
    }
    uint s=slot(id,4);
    summary[s]=lo;summary[s+32]=hi;summary[s+64]=dx;summary[s+96]=dy;
}
