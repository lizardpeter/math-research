#include "scene.slang"

// Each 64x64 receiver region has a local 72x72 map. The four-texel
// border is regenerated from neighboring casters in the receiver's basis.
[[vk::binding(0,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> image;
bool oneBit(int scene) {
#if FORMAT==3
    return scene==0 || scene==2 || scene==4 || scene==5;
#else
    return false;
#endif
}

[shader("compute")] [numthreads(128,1,1)]
void pack(uint3 id:SV_DispatchThreadID) {
    int scene=int(cfg.phase>>3), t=int(cfg.phase&7);
    uint q=id.x;
    if(oneBit(scene)) {
        // Each subgroup produces four horizontal words, one per row.
        int2 p=int2(q%2304,(q/2304)*4);
        int2 cell=p/72;
        int2 first=p-8*cell-4;
        int level=terrace(64*cell,scene);
        [ForceUnroll] for(int i=0;i<4;i++) {
            int2 xy=clamp(first+int2(0,i),int2(0),int2(2047));
            uint bits=WaveActiveBallot(heightAt(xy,scene,t)-level<=45).x;
            if(WaveIsFirstLane()) data[(p.y+i)*72+(p.x>>5)]=bits;
        }
    } else {
        int2 p=int2((q%576)*4,q/576);
        int2 cell=p/72;
        int2 first=p-8*cell-4;
        int level=terrace(64*cell,scene);
        uint word=0;
        [ForceUnroll] for(int i=0;i<4;i++) {
            int2 xy=clamp(first+int2(i,0),int2(0),int2(2047));
            int height=heightAt(xy,scene,t)-level;
            word|=uint(clamp(height-45,0,40))<<(8*i);
        }
        data[q]=word;
    }
}
uint joinWords(uint a,uint b,uint s) {
    return (a>>s)|(s==0 ? 0u : b<<((32u-s)&31));
}

int filterBits(int2 base,int2 phase) {
    uint start=uint(base.x)>>5,shift=uint(base.x)&31;
    int total=0;
    [ForceUnroll] for(int j=0;j<8;j++) {
        uint k=uint(base.y+j)*72;
        uint bits=joinWords(data[k+start],data[k+min(start+1,71u)],shift);
        int row=int(countbits(bits&127u))*16+phase.x*(int((bits>>7)&1)-int(bits&1));
        total+=row*(j==0?16-phase.y:(j==7?phase.y:16));
    }
    return total;
}

int filterBytes(int2 base,int2 phase) {
    // At offset (-3,-3), T-45 = 64 - 9 - 6 - 45 - floor(phase slope).
    int limit=4-((3*phase.x+2*phase.y)>>4);
    uint start=uint(base.x)>>2,shift=(uint(base.x)&3)*8;
    int total=0;
    [ForceUnroll] for(int j=0;j<8;j++) {
        uint k=uint(base.y+j)*576;
        uint a=data[k+start],b=data[k+start+1],c=data[k+min(575u,start+2)];
        uint lo=joinWords(a,b,shift),hi=joinWords(b,c,shift);
        uint r=0x89868380u+0x01010101u*uint(limit+2*j);
        uint left=(r-lo)&0x80808080u;
        uint right=(r+0x0c0c0c0cu-hi)&0x80808080u;
        int row=16*int(countbits(left)+countbits(right&0x00808080u));
        row+=phase.x*(int(right>>31)-int((left>>7)&1));
        total+=row*(j==0?16-phase.y:(j==7?phase.y:16));
    }
    return total;
}

[shader("compute")] [numthreads(128,1,1)]
void filterCode(uint3 id:SV_DispatchThreadID) {
    int q=int(id.x),scene=int(cfg.phase>>3),t=int(cfg.phase&7);
#if TILED
    int2 xy=int2(((q>>7)&63)*16+(q&15),(q>>13)*8+((q>>4)&7));
#else
    int2 xy=int2(q&1023,q>>10);
#endif
    int2 uv=camera(xy,scene,t);
    int2 center=uv>>4, base=center+8*(center>>6)+1, phase=uv&15;
    int result;
    [branch] if(oneBit(scene)) result=filterBits(base,phase);
    else result=filterBytes(base,phase);
    uint key=uint(xy.x+xy.y*1024);
#if DIAGNOSTIC
    image[key]=uint(result)|(2u<<16);
#else
    image[key]=shade(uv,uint(result));
#endif
}
