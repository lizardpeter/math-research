#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Word = uint64_t;
constexpr int W=64, H=32, tiles=W*H, objects=1536, frames=12, levels=11;
static_assert(objects < (1 << levels));
struct Obj {
    int x,y,w,h,z;
    bool same(const Obj &o) const {
        return x==o.x && y==o.y && w==o.w && h==o.h && z==o.z;
    }
};
struct Plane {int a,dx,dy;};
struct alignas(32) Cell {int16_t v[64];};
struct Image {
    array<Obj,objects> input;
    array<Cell,tiles> base;
};
struct Result {Word taps; int weight;};
struct Case {string name; int moving,updates;};
const vector<Case> cases{
    {"empty",0,0},{"still",0,0},{"one",15,20},{"repeat",15,20},
    {"few",154,20},{"rotate",154,20},{"half",768,20},{"all",1536,20},
    {"background",0,2048},{"switch",15,20},{"pile",154,20},{"singleTap",0,128}
};
void require(bool ok,const char *s) {
    if (!ok) throw runtime_error(s);
}
constexpr int axis(int x) {return x<4 ? x+1 : 8-x;}

struct Input {
    array<Plane,tiles> planes;
    vector<Image> images;
    Input(Case c) : images(frames) {
        mt19937 rng(c.name=="repeat" ? 530917 : 97213);
        auto draw = [&](int n){return int(rng()%n);};
        auto refresh = [&](int t,Cell &d) {
            auto p=planes[t];
            for(int i=0;i<64;i++)
                d.v[i]=int16_t(p.a+p.dx*(i%8)+p.dy*(i/8)+draw(33)-12);
        };
        auto object = [&](int i) {
            int z=160+draw(81);
            int x=draw(64*W+160)-144, y=draw(64*H+160)-144;
            int w=8+draw(242), h=8+draw(194);
            if (c.name=="pile" && i<520) {
                x=1812; y=852; z=90; w=177; h=199;
            }
            return Obj{x-z,y+z,c.name=="empty" ? 0 : w,h,z};
        };
        auto &first=images[0];
        for(int t=0;t<tiles;t++) {
            planes[t]={190+draw(21),draw(13)-6,draw(13)-6};
            refresh(t,first.base[t]);
        }
        for(int j=0;j<objects;j++) first.input[j]=object(j);
        vector<int> ids(objects),cells(tiles);
        iota(ids.begin(),ids.end(),0);
        iota(cells.begin(),cells.end(),0);
        shuffle(ids.begin(),ids.end(),rng);
        for(int f=1;f<frames;f++) {
            images[f]=images[f-1];
            auto &image=images[f];
            if(c.name=="rotate") shuffle(ids.begin(),ids.end(),rng);
            int moves=c.name=="switch" && f==6 ? objects : c.moving;
            for(int j=0;j<moves;j++) {
                int id=ids[j];
                auto &o=image.input[id];
                if(!o.w) o=object(id);
                else if((j+f)%17==0) o.w=0;
                else {
                    o.x+=draw(49)-24;
                    o.y+=draw(49)-24;
                    o.z+=draw(9)-4;
                }
            }
            shuffle(cells.begin(),cells.end(),rng);
            int edits=c.name=="switch" && f==6 ? tiles : c.updates;
            for(int i=0;i<edits;i++) {
                int t=cells[i];
                if(c.name=="singleTap") {
                    int k=draw(64);
                    auto p=planes[t];
                    auto &v=image.base[t].v[k];
                    int z=p.a+p.dx*(k%8)+p.dy*(k/8);
                    v=int16_t(z-int(v>=z));
                } else refresh(t,image.base[t]);
            }
        }
    }
};

// A tile count may exceed 255. Ground truth uses unprojected rectangle
// edges, a scalar per-tap receiver and full layer multiplicities.
struct Truth {
    vector<Cell> hits;
    vector<Result> answer;
    long long ties=0, layers=0, peak=0, moved=0, added=0, removed=0, baseEdits=0;
    long long stale=0;
    explicit Truth(const Input &src) : hits(tiles*frames),answer(tiles*frames) {
        for(int f=0;f<frames;f++) {
            auto &image=src.images[f];
            for(int j=0;j<objects;j++) {
                Obj o=image.input[j];
                if(f) {
                    auto a=src.images[f-1].input[j];
                    moved+=!o.same(a);
                    added+=o.w&&!a.w;
                    removed+=!o.w&&a.w;
                }
                if(!o.w) continue;
                int left=o.x+o.z,top=o.y-o.z;
                for(int y=max(0,top/8-2);y<min(8*H,(top+o.h)/8+3);y++) {
                    int py=8*y+4+o.z;
                    if(py<o.y || py>=o.y+o.h) continue;
                    for(int x=max(0,left/8-2);x<min(8*W,(left+o.w)/8+3);x++) {
                        int px=8*x+4-o.z;
                        if(px<o.x || px>=o.x+o.w) continue;
                        int t=(y/8)*W+x/8,k=(y%8)*8+x%8;
                        auto p=src.planes[t];
                        int r=p.a+p.dx*(x%8)+p.dy*(y%8);
                        ties+=r==o.z;
                        layers++;
                        if(r>o.z) ++hits[f*tiles+t].v[k];
                    }
                }
            }
            for(int t=0;t<tiles;t++) {
                auto p=src.planes[t];
                if(f) baseEdits+=memcmp(&image.base[t],&src.images[f-1].base[t],sizeof(Cell))!=0;
                Result out{};
                for(int k=0;k<64;k++) {
                    int z=p.a+p.dx*(k%8)+p.dy*(k/8);
                    int n=hits[f*tiles+t].v[k];
                    peak=max(peak,(long long)n);
                    bool pass=image.base[t].v[k]>=z;
                    if(f && !n) stale+=pass!=(src.images[f-1].base[t].v[k]>=z);
                    if(!n && pass) {
                        out.taps|=Word(1)<<k;
                        out.weight+=axis(k%8)*axis(k/8);
                    }
                }
                answer[f*tiles+t]=out;
            }
        }
    }
};
