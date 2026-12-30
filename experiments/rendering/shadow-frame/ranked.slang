#include "scene.slang"

[[vk::binding(0,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> image;

[shader("compute")] [numthreads(128,1,1)]
void pack(uint3 id:SV_DispatchThreadID) {
    int scene=int(cfg.phase>>3), t=int(cfg.phase&7);
    uint q=id.x;
#if FORMAT==0
    int2 p=int2((q&1023)*2,q>>10);
    int z=ground(p);
    data[2*q]=uint(z-heightAt(p,scene,t));
    data[2*q+1]=uint(z+3-heightAt(p+int2(1,0),scene,t));
#else
    int2 p=int2((q&511)*4,q>>9);
#if FORMAT==3
    [ForceUnroll] for(int i=0;i<2;i++) {
        uint a=heightAt(p+int2(2*i,0),scene,t);
        uint b=heightAt(p+int2(2*i+1,0),scene,t);
        data[2*q+i]=a|(b<<16);
    }
#else
    uint word=0;
    [ForceUnroll] for(int i=0;i<4;i++)
        word|=uint(rankOf(heightAt(p+int2(i,0),scene,t),scene))<<(8*i);
    data[q]=word;
#endif
#endif
}

uint shiftPair(uint a,uint b,uint shift) {
    return (a>>shift)|(shift==0 ? 0u : b<<((32u-shift)&31));
}

// Compare unsigned bytes with no cross-byte borrows. Test the low seven
// bits by subtraction. If the high bits differ the threshold's bit wins.
uint compare4(uint t,uint h,bool small) {
    const uint high=0x80808080u;
#if FORMAT==2
    [branch] if(small) return ((t|high)-h)&high;
#endif
    uint low=((t|high)-(h&~high))&high;
    uint differ=(t^h)&high;
    return (t&differ)|(low&~differ);
}

int evaluate(int2 base,int2 phase,int reference,int scene) {
    int total=0;
    int limit=ground(base)-reference;
#if FORMAT==1 || FORMAT==2
    // All 40 consecutive thresholds for the current plane are present.
    // Within that interval the rank increases by one per height unit.
    limit=rankOf(limit,scene);
    bool small=levelCount(scene)==3;
    uint first=uint(base.x)>>2,shift=(uint(base.x)&3)*8;
#endif
    [ForceUnroll] for(int j=0;j<8;j++) {
        int row=0;
#if FORMAT==0
        [ForceUnroll] for(int i=0;i<8;i++) {
            int w=i==0 ? 16-phase.x : (i==7 ? phase.x : 16);
            row+=data[(base.y+j)*2048+base.x+i]>=uint(reference) ? w : 0;
        }
#elif FORMAT==3
        uint first=uint(base.x)>>1,shift=(uint(base.x)&1)*16;
        uint k=uint(base.y+j)*1024;
        uint a=data[k+first];
        [ForceUnroll] for(int i=0;i<4;i++) {
            uint b=data[k+min(1023u,first+i+1)];
            uint h=shiftPair(a,b,shift);
            uint thresholds=0x80038000u+0x00010001u*uint(limit+2*j+6*i);
            uint pass=(thresholds-h)&0x80008000u;
            row+=16*int(countbits(pass));
            if(i==0) row-=phase.x*int((pass>>15)&1);
            if(i==3) row-=(16-phase.x)*int(pass>>31);
            a=b;
        }
#else
        uint k=uint(base.y+j)*512;
        uint a=data[k+first],b=data[k+first+1],c=data[k+min(511u,first+2)];
        uint r=0x09060300u+0x01010101u*uint(limit+2*j);
        uint left=compare4(r,shiftPair(a,b,shift),small);
        uint right=compare4(r+0x0c0c0c0cu,shiftPair(b,c,shift),small);
        row=16*int(countbits(left)+countbits(right&0x00808080u));
        row+=phase.x*(int(right>>31)-int((left>>7)&1));
#endif
        total+=row*(j==0 ? 16-phase.y : (j==7 ? phase.y : 16));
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
    int reference=24576+((3*uv.x+2*uv.y)>>4)-64-terrace(uv>>4,scene);
    int result=evaluate((uv>>4)-3,uv&15,reference,scene);
    uint key=uint(xy.x+xy.y*1024);
#if DIAGNOSTIC
    image[key]=uint(result)|(2u<<16);
#else
    image[key]=shade(uv,uint(result));
#endif
}
