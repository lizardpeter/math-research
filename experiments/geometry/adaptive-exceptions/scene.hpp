#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <intrin.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Pair=uint32_t;
using Pairs=vector<Pair>;
using Axis=vector<int>;
using Clock=chrono::steady_clock;
constexpr int ticks=64, h=12, axes=3;

struct Frame {
    Axis v[axes];
    void size(int n) {for(auto &a:v) a.resize(n);}
};
struct Spec {
    string name;
    int n,side,fast;
    unsigned seed;
};
const vector<Spec> traces{
    {"equal",640,768,16,22743},{"steady",2048,1152,0,23719},
    {"few",2048,1152,16,23719},{"many",2048,1152,192,23719},
    {"rotate",2048,1152,128,93103},{"burst",2048,1152,32,93103},
    {"dense",2048,512,48,55139},{"all",2048,1152,2048,23719},
    {"large",4096,1408,256,19937},{"repeat",4096,1408,256,63497},
    {"storm",4096,1408,24,63497}
};
void require(bool ok,const char *msg) {
    if(!ok) throw runtime_error(msg);
}
Pair key(int i,int j) {return (Pair(max(i,j))<<16)|Pair(min(i,j));}

struct Path {
    Spec cfg;
    Frame radius;
    int width=0,domain;
    vector<Frame> frames=vector<Frame>(ticks);
    explicit Path(Spec c) : cfg(c) {
        int n=c.n;
        domain=c.side+3*ticks+64;
        require(n%8==0 && n<65536,"population");
        mt19937 rng(c.seed);
        auto pick=[&](int m){return int(rng()%m);};
        Frame pos,vel;
        pos.size(n);
        vel.size(n);
        radius.size(n);
        for(int a=0;a<3;a++)
            for(int i=0;i<n;i++) {
                pos.v[a][i]=pick(c.side);
                radius.v[a][i]=c.name=="equal" ? 12 : 4+pick(17);
                width=max(width,2*radius.v[a][i]);
            }
        vector<int> rank(n);
        iota(rank.begin(),rank.end(),0);
        shuffle(rank.begin(),rank.end(),rng);
        for(int t=0;t<ticks;t++) {
            Frame &f=frames[t];
            f.size(n);
            bool burst=c.name=="burst" || c.name=="storm";
            bool high=burst && ((t>=16 && t<24) || (t>=40 && t<48));
            int fast=high ? (c.name=="storm" ? n : 3*n/8) : c.fast;
            int base=(c.name=="rotate" || burst) ? (t/8)*c.fast : 0;
            for(int i=0;i<n;i++) {
                int speed=((rank[i]+n-base%n)%n<fast) ? 9 : 1;
                for(int a=0;a<3;a++) {
                    int &x=pos.v[a][i], &u=vel.v[a][i];
                    if(t%8==0) u=pick(2*speed+1)-speed;
                    if(t) {
                        if(x+u<0 || x+u>=c.side) u=-u;
                        x+=u;
                    }
                    f.v[a][i]=x+(a==0 ? 3*t : 0);
                }
            }
            // Teleport two objects to an exact face contact, then let them
            // separate again. The solvers see only coordinates and radii.
            if(t%13==6 || t==0) {
                int i=(37*t)%n,j=(i+1)%n;
                for(int a=0;a<3;a++) {
                    f.v[a][i]=domain-50;
                    f.v[a][j]=domain-50+(a==0 ? radius.v[a][i]+radius.v[a][j] : 0);
                }
            }
        }
    }
    bool hit(const Frame &p,int i,int j,int pad=0) const {
        for(int a=0;a<3;a++)
            if(abs(p.v[a][i]-p.v[a][j])>radius.v[a][i]+radius.v[a][j]+pad) return false;
        return true;
    }
    // Independent endpoint sweep. It works directly with closed [low,high]
    // intervals, without any grid, padding or displacement model.
    Pairs sweep(const Frame &p) const {
        vector<int> ids(cfg.n);
        iota(ids.begin(),ids.end(),0);
        auto lo=[&](int a,int i){return p.v[a][i]-radius.v[a][i];};
        auto hi=[&](int a,int i){return p.v[a][i]+radius.v[a][i];};
        sort(ids.begin(),ids.end(),[&](int i,int j){return lo(0,i)<lo(0,j);});
        Pairs out;
        for(int i=0;i<cfg.n;i++) {
            int u=ids[i];
            for(int j=i+1;j<cfg.n && lo(0,ids[j])<=hi(0,u);j++) {
                int v=ids[j];
                if(lo(1,u)<=hi(1,v) && lo(1,v)<=hi(1,u) &&
                   lo(2,u)<=hi(2,v) && lo(2,v)<=hi(2,u))
                    out.push_back(key(u,v));
            }
        }
        sort(out.begin(),out.end());
        return out;
    }
    void verify(const Frame &p,const Pairs &truth) const {
        for(const auto &a:p.v)
            for(int x:a) require(x>=0 && x<domain,"domain");
        size_t k=0;
        for(int i=1;i<cfg.n;i++)
            for(int j=0;j<i;j++)
                if(hit(p,i,j)) {
                    require(k<truth.size() && truth[k]==key(i,j),"sweep mismatch");
                    ++k;
                }
        require(k==truth.size(),"extra pair");
    }
};
