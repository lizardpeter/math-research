// One receiver plane in light coordinates. Moving elevated casters are
// outside the primary view. Depth units are 1/65536. Pixel centers and
// the affine camera use fixed point with four fractional bits.
struct Config {uint phase;};
[[vk::push_constant]] ConstantBuffer<Config> cfg;

int ground(int2 p) {return 24576+3*p.x+2*p.y;}
int occluderAt(int2 p,int scene,int t) {
    int x=p.x+11*t+37*scene;
    int y=p.y-7*t+13*scene;
    if(scene==2 || scene==5) {
        int mask=scene==2 ? 31 : 7;
        return ((x+(y>>2))&mask)<=(mask>>1) ? 768 : 0;
    }
    if(scene==1 || scene==6) {
        bool gate=(x&127)<102 && (y&127)<110;
        int level=scene==1 ? 60+((x^y)&7) : 40+8*t;
        return gate ? level : 0;
    }
    if(scene==7) {
        int u=(x&63)-32,v=(y&63)-32;
        return u*u+v*v<=23*23 ? 2048 : 0;
    }
    int a=x&255,b=y&255;
    int u=a-188,v=b-174;
    return (a<104 && b<198) || (u*u+v*v<52*52) ? 1536 : 0;
}

#ifdef TERRACES
#include "levels.slang"
#else
int heightAt(int2 p,int scene,int t) {return occluderAt(p,scene,t);}
#endif

int2 camera(int2 pixelXY,int scene,int t) {
    int s=scene==4 ? 19-2*t : scene==5 ? 23 : scene==6 ? 10+2*t : scene==7 ? 21 : 15+scene;
    int h=scene==3 ? 2*t-7 : scene==5 ? t-4 : scene==6 ? 4-t : 3-scene;
    int2 d=pixelXY-512;
    int2 move=(2*t-7)*int2(41+7*scene,11*scene-37)+int2(53*scene-121,199-67*scene);
    return 16384+move+int2(s*d.x+h*d.y,s*d.y-h*d.x);
}

uint shade(int2 uv,uint visible) {
    uint tile=uint(((uv.x>>9)^(uv.y>>9))&1);
    uint stripe=uint((uv.x+uv.y)>>6)&15;
    uint3 albedo=tile!=0 ? uint3(212,147+stripe,92) : uint3(83,135+stripe,184);
    uint light=32+(223*visible+6272)/12544;
    uint3 rgb=(albedo*light+127)/255;
    uint alpha=(255*visible+6272)/12544;
    return rgb.x|(rgb.y<<8)|(rgb.z<<16)|(alpha<<24);
}
