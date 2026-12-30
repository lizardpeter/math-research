struct Config { uint radius; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint> pixels;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> rows;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> blur;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> outputImage;

uint address(int x, int y) {
    return uint(clamp(x,0,511) + 512*clamp(y,0,255));
}
// Channels are a smoothed value and a detail-enhanced value.
uint finishPixel(uint center, uint total) {
    uint width=2*cfg.radius+1;
    uint mean=total/(width*width);
    int delta=int(center)-int(mean);
    int sharp=int(center)+(abs(delta)>128 ? delta : 0);
    return mean | (uint(clamp(sharp,0,65535))<<16);
}

groupshared uint parts[16*16];

[shader("compute")] [numthreads(128,1,1)]
void filterImage(uint3 gid:SV_GroupID, uint tid:SV_GroupIndex) {
    int x0=16*int(gid.x%32), y0=8*int(gid.x/32);
    int x=x0+int(tid%16), y=y0+int(tid/16);
    int r=int(cfg.radius);
    uint i=address(x,y), total=0;
#if MODE == 0
    for(int k=-r;k<=r;k++) total+=pixels[address(x+k,y)];
    rows[i]=total;
#elif MODE == 1 || MODE == 3
    for(int k=-r;k<=r;k++) total+=rows[address(x,y+k)];
#if MODE == 1
    blur[i]=total;
#else
    outputImage[i]=finishPixel(pixels[i],total);
#endif
#elif MODE == 2
    outputImage[i]=finishPixel(pixels[i],blur[i]);
#elif MODE == 4
    for(int j=-r;j<=r;j++)
        for(int k=-r;k<=r;k++) total+=pixels[address(x+k,y+j)];
    outputImage[i]=finishPixel(pixels[i],total);
#elif MODE == 5
    // Include up to four halo rows on either side.
    for(int j=int(tid);j<16*(8+2*r);j+=128) {
        uint sum=0;
        for(int k=-r;k<=r;k++) sum+=pixels[address(x+k,y0+j/16-r)];
        parts[j]=sum;
    }
    GroupMemoryBarrierWithGroupSync();
    for(int j=0;j<=2*r;j++) total+=parts[tid+16*j];
    outputImage[i]=finishPixel(pixels[i],total);
#endif
}
