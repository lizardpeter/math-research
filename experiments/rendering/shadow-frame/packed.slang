#include "../shadow-frame/scene.slang"
// FORMAT 0 = 32-bit depth, 1 = clipped height bytes,
// 2 = horizontal visibility words when separated, 3 = groups of four rows.
[[vk::binding(0,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> image;
bool separated(int scene,int t) {
    if(scene==1) return false;
    int h=40+8*t;
    return scene!=6 || h<=45 || h>84;
}
uint indexOf(uint row,uint word) {
#if FORMAT==3
    return ((row/4)*64+word)*4+row%4;
#else
    return row*64+word;
#endif
}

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
#if FORMAT>=2
    if(separated(scene,t)) {
        // One lane per column. Each wave packs 32 columns at four rows.
        uint x=q&2047,y=(q>>11)*4;
        [ForceUnroll] for(uint j=0;j<4;j++) {
            uint word=WaveActiveBallot(heightAt(int2(x,y+j),scene,t)<=45).x;
            if(WaveIsFirstLane()) data[indexOf(y+j,x>>5)]=word;
        }
        return;
    }
#endif
    int2 p=int2((q&511)*4,q>>9);
    uint word=0;
    [ForceUnroll] for(int i=0;i<4;i++) {
        int h=heightAt(p+int2(i,0),scene,t);
        word|=uint(clamp(h-45,0,40))<<(8*i);
    }
    data[q]=word;
#endif
}

uint shiftPair(uint a,uint b,uint shift) {
    return (a>>shift)|(shift==0 ? 0u : b<<((32u-shift)&31));
}

int score8(uint bits,int fx) {
    return int(countbits(bits&127u))*16 + fx*(int((bits>>7)&1)-int(bits&1));
}

int visibleBits(int2 base,int2 phase) {
    int total=0;
    uint start=uint(base.x)>>5,shift=uint(base.x)&31;
    [ForceUnroll] for(int j=0;j<8;j++) {
        uint row=uint(base.y+j);
        uint a=data[indexOf(row,start)];
        uint b=data[indexOf(row,min(63u,start+1))];
        uint bits=shiftPair(a,b,shift);
        int w=j==0 ? 16-phase.y : (j==7 ? phase.y : 16);
        total+=w*score8(bits,phase.x);
    }
    return total;
}

int visibleBytes(int2 base,int2 phase,int reference) {
    int total=0;
    uint first=uint(base.x)>>2,shift=(uint(base.x)&3)*8;
    int limit=ground(base)-reference-45;
    [ForceUnroll] for(int j=0;j<8;j++) {
        uint k=uint(base.y+j)*512;
        uint a=data[k+first],b=data[k+first+1],c=data[k+min(511u,first+2)];
        uint lo=shiftPair(a,b,shift),hi=shiftPair(b,c,shift);
        // Every byte of threshold is in 0..39. Set the high bits before
        // subtracting so no lane can borrow from its neighbor.
        uint r=0x80808080u+0x09060300u+0x01010101u*uint(limit+2*j);
        uint left=(r-lo)&0x80808080u;
        uint right=(r+0x0c0c0c0cu-hi)&0x80808080u;
        int row=16*int(countbits(left)+countbits(right&0x00808080u));
        row+=phase.x*(int(right>>31)-int((left>>7)&1));
        total+=row*(j==0 ? 16-phase.y : (j==7 ? phase.y : 16));
    }
    return total;
}

int rawDepth(int2 base,int2 phase,int reference) {
    int total=0;
    [ForceUnroll] for(int j=0;j<8;j++) {
        int row=0;
        [ForceUnroll] for(int i=0;i<8;i++) {
            int col=i==0 ? 16-phase.x : (i==7 ? phase.x : 16);
            row+=data[(base.y+j)*2048+base.x+i]>=uint(reference) ? col : 0;
        }
        total+=row*(j==0 ? 16-phase.y : (j==7 ? phase.y : 16));
    }
    return total;
}

[shader("compute")] [numthreads(128,1,1)]
void filterCode(uint3 id:SV_DispatchThreadID) {
    int q=int(id.x),scene=int(cfg.phase>>3), t=int(cfg.phase&7);
#if TILED
    int2 xy=int2(((q>>7)&63)*16+(q&15),(q>>13)*8+((q>>4)&7));
#else
    int2 xy=int2(q&1023,q>>10);
#endif
    int2 uv=camera(xy,scene,t),base=(uv>>4)-3,phase=uv&15;
    int reference=24576+((3*uv.x+2*uv.y)>>4)-64;
    int result;
#if FORMAT==0
    result=rawDepth(base,phase,reference);
#elif FORMAT==1
    result=visibleBytes(base,phase,reference);
#else
    [branch] if(separated(scene,t)) result=visibleBits(base,phase);
    else result=visibleBytes(base,phase,reference);
#endif
    uint key=uint(xy.x+xy.y*1024);
#if DIAGNOSTIC
    image[key]=uint(result)|(2u<<16);
#else
    image[key]=shade(uv,uint(result));
#endif
}
