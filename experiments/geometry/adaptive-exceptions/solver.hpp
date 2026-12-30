#pragma once
#include "scene.hpp"
using Vec=__m256i;
inline Vec load(const Axis &a,int i) {
    return _mm256_loadu_si256(reinterpret_cast<const Vec *>(a.data()+i));
}
inline Vec fill32(int v) {return _mm256_set1_epi32(v);}
inline int mask8(Vec a) {return _mm256_movemask_ps(_mm256_castsi256_ps(a));}
inline int first(unsigned long &m) {
    unsigned long i;
    _BitScanForward(&i,m);
    m&=m-1;
    return int(i);
}
int displacement(const Axis &a,const Axis &b) {
    int n=int(a.size());
    Vec sum=fill32(0);
    for(int i=0;i<n;i+=8)
        sum=_mm256_add_epi32(sum,_mm256_sub_epi32(load(a,i),load(b,i)));
    auto s=_mm_add_epi32(_mm256_castsi256_si128(sum),_mm256_extracti128_si256(sum,1));
    s=_mm_hadd_epi32(s,s);
    s=_mm_hadd_epi32(s,s);
    int v=_mm_cvtsi128_si32(s);
    return (v+(v<0 ? -n/2 : n/2))/n;
}
enum Rule {Grid,Zero,Scan32,Scan96,ScanAuto,Local32,Local96,Quarter,Unlimited,LocalAuto};
const vector<string> methods{"grid","zero","scan32","scan96","scanAuto","local32","local96",
                             "quarter","unlimited","localAuto"};
struct Stats {
    int builds=0,peak=0,charged=0;
    long long exceptions=0,visits=0,budgets=0;
};
inline double elapsed(Clock::time_point start) {
    return chrono::duration<double,nano>(Clock::now()-start).count();
}

// Both adaptive rules start afresh each sequence. The first successful
// excursion is priced using a prior. Only completed intervals update costs.
struct Prices {
    double rebuild=0,unit=0;
    void build(double cost) {rebuild=rebuild ? .75*rebuild+.25*cost : cost;}
    void observe(double cost,int count) {
        if(count>=4) unit=unit ? .75*unit+.25*cost/count : cost/count;
    }
    int budget(int n,bool scan) const {
        if(!unit) return scan ? min(96,n) : n/4;
        return clamp(int(.65*rebuild/unit),1,n);
    }
};

struct Solver {
    const Path &p;
    int n,step=0,side=0,center[3]{};
    Axis heads,next,extraSlots,exceptions;
    vector<unsigned char> bad;
    Frame anchor;
    Pairs candidates;
    vector<Pairs> result=vector<Pairs>(ticks);
    Prices price;
    Stats info;

    Solver(const Path &src) : p(src),n(src.cfg.n),next(2*n),extraSlots(n),bad(n) {
        anchor.size(n);
        exceptions.reserve(n);
    }
    int slot(int x,int y,int z) const {
        auto cell=[&](int a){return 1+clamp(a,0,p.domain-1)/step;};
        return cell(x)+side*(cell(y)+side*cell(z));
    }
    template<class F> inline void nearby(int k,F process) {
        for(int z=-1;z<=1;z++)
            for(int y=-1;y<=1;y++) {
                int row=k+side*(y+z*side);
                for(int x=-1;x<=1;x++)
                    for(int a=heads[row+x];a>=0;a=next[a])
                        process(a);
            }
    }
    void rebuild(const Frame &f,int pad,Pairs &out) {
        ++info.builds;
        candidates.clear();
        if(pad) anchor=f;
        step=p.width+pad;
        side=(p.domain+step-1)/step+2;
        heads.assign(side*side*side,-1);
        for(int i=0;i<n;i++) {
            int k=slot(f.v[0][i],f.v[1][i],f.v[2][i]);
            nearby(k,[&](int j){
                ++info.visits;
                if(pad) {
                    if(!p.hit(f,i,j,pad)) return;
                    candidates.push_back(key(i,j));
                }
                if(p.hit(f,i,j)) out.push_back(key(i,j));
            });
            next[i]=heads[k];
            heads[k]=i;
        }
    }
    bool classify(const Frame &f,int budget) {
        for(int i:exceptions) bad[i]=0;
        exceptions.clear();
        for(int a=0;a<3;a++) center[a]=displacement(f.v[a],anchor.v[a]);
        for(int i=0;i<n;i+=8) {
            Vec high=fill32(0);
            for(int a=0;a<3;a++) {
                auto d=_mm256_sub_epi32(load(f.v[a],i),load(anchor.v[a],i));
                high=_mm256_max_epi32(high,_mm256_abs_epi32(_mm256_sub_epi32(d,fill32(center[a]))));
            }
            unsigned long m=mask8(_mm256_cmpgt_epi32(high,fill32(h)));
            while(m) {
                int j=i+first(m);
                exceptions.push_back(j);
                bad[j]=1;
                if(int(exceptions.size())>budget) return false;
            }
        }
        return true;
    }
    void scan(const Frame &f,Pairs &out) {
        info.visits+=n*exceptions.size();
        for(int i:exceptions) {
            for(int j=0;j<n;j+=8) {
                Vec outside=fill32(0);
                for(int a=0;a<3;a++) {
                    auto &v=f.v[a];
                    auto &w=p.radius.v[a];
                    Vec d=_mm256_abs_epi32(_mm256_sub_epi32(fill32(v[i]),load(v,j)));
                    Vec size=_mm256_add_epi32(fill32(w[i]),load(w,j));
                    outside=_mm256_or_si256(outside,_mm256_cmpgt_epi32(d,size));
                }
                unsigned long m=255^mask8(outside);
                while(m) {
                    int k=j+first(m);
                    if(k<i || !bad[k]) out.push_back(key(i,k));
                }
            }
        }
    }
    void local(const Frame &f,Pairs &out) {
        // A node below n is an old position. Nodes n+i are temporary
        // positions of exceptions, in the anchor's coordinate system.
        for(int i:exceptions) {
            int k=slot(f.v[0][i]-center[0],f.v[1][i]-center[1],f.v[2][i]-center[2]);
            nearby(k,[&](int a) {
                ++info.visits;
                if(a<n && bad[a]) return;
                int j=a<n ? a : a-n;
                if(p.hit(f,i,j)) out.push_back(key(i,j));
            });
            extraSlots[i]=k;
            next[n+i]=heads[k];
            heads[k]=n+i;
        }
        for(auto it=exceptions.rbegin();it!=exceptions.rend();++it) {
            int i=*it;
            heads[extraSlots[i]]=next[n+i];
        }
    }
    void tick(int t,Rule m) {
        const Frame &f=p.frames[t];
        Pairs &out=result[t];
        out.clear();
        if(m==Grid) {
            rebuild(f,0,out);
            return;
        }
        bool vec=m>=Scan32 && m<=ScanAuto;
        bool adaptive=m==ScanAuto || m==LocalAuto;
        int budget=0;
        if(m==Scan32 || m==Local32) budget=32;
        if(m==Scan96 || m==Local96) budget=96;
        if(m==Quarter) budget=n/4;
        if(m==Unlimited) budget=n;
        if(adaptive) budget=price.budget(n,vec);
        info.budgets+=budget;
        if(t==0 || !classify(f,budget)) {
            auto start=adaptive ? Clock::now() : Clock::time_point{};
            rebuild(f,2*h,out);
            if(adaptive) price.build(elapsed(start));
            return;
        }
        info.visits+=candidates.size();
        for(Pair id:candidates) {
            int i=id>>16,j=id&65535;
            if(!bad[i] && !bad[j] && p.hit(f,i,j)) out.push_back(id);
        }
        int k=int(exceptions.size());
        if(!k) return;
        info.exceptions+=k;
        info.peak=max(info.peak,k);
        auto start=adaptive ? Clock::now() : Clock::time_point{};
        if(vec) scan(f,out);
        else local(f,out);
        if(adaptive) {
            price.observe(elapsed(start),k);
            ++info.charged;
        }
    }
    void reset() {
        fill(bad.begin(),bad.end(),static_cast<unsigned char>(0));
        exceptions.clear();
        price={};
        info={};
    }
};
