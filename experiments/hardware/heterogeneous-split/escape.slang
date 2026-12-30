struct Config { uint limit; };
[[vk::push_constant]] ConstantBuffer<Config> cfg;
[[vk::binding(0,0)]] StructuredBuffer<uint> coords;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> outputImage;

[shader("compute")] [numthreads(128,1,1)]
void escape(uint3 id:SV_DispatchThreadID) {
    uint p=coords[id.x];
    int a=int(p & 65535)-8192, b=int(p>>16)-6144;
    int x=0,y=0;
    uint count=0;
    [loop] while(count < cfg.limit) {
        int xx=x*x, yy=y*y;
        if(xx+yy >= 4*4096*4096) break;
        y=b+((x*y)>>11);
        x=a+((xx-yy)>>12);
        count++;
    }
    outputImage[id.x]=count;
}
