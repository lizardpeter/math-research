#pragma once
#include "scene.hpp"

using Vec=__m256i;
inline Vec read16(const Cell &c,int k) {
    return _mm256_load_si256(reinterpret_cast<const Vec *>(c.v+k));
}
inline void write16(Cell &c,int k,Vec v) {
    _mm256_store_si256(reinterpret_cast<Vec *>(c.v+k),v);
}
inline Vec fill16(int x) {return _mm256_set1_epi16(short(x));}
inline unsigned pack(Vec a,Vec b) {
    auto p=_mm256_permute4x64_epi64(_mm256_packs_epi16(a,b),0xd8);
    return unsigned(_mm256_movemask_epi8(p));
}
inline Word mask(Vec a,Vec b,Vec c,Vec d) {
    return Word(pack(a,b))|(Word(pack(c,d))<<32);
}
inline Word baseMask(const Cell &ref,const Cell &d) {
    return ~mask(_mm256_cmpgt_epi16(read16(ref,0),read16(d,0)),
                 _mm256_cmpgt_epi16(read16(ref,16),read16(d,16)),
                 _mm256_cmpgt_epi16(read16(ref,32),read16(d,32)),
                 _mm256_cmpgt_epi16(read16(ref,48),read16(d,48)));
}
inline bool sameBase(const Cell &a,const Cell &b) {
    auto x=[&](int k){return _mm256_xor_si256(read16(a,k),read16(b,k));};
    auto both=_mm256_or_si256(_mm256_or_si256(x(0),x(16)),_mm256_or_si256(x(32),x(48)));
    return _mm256_testz_si256(both,both)!=0;
}
inline int weight(Word m) {
    return int(__popcnt64(m&0xa500a50000a500a5ull)+2*__popcnt64(m&0x66a5c30000c3a566ull)
             +4*__popcnt64(m&0x18665aa5a55a6618ull)+8*__popcnt64(m&0x00183c66663c1800ull)
             +16*__popcnt64(m&0x0000001818000000ull));
}

struct Rect {int l,t,r,b,z;};
inline Rect project(Obj o) {
    // Centers are at 8*x+4. The first center on or beyond an edge is
    // ceil((edge-4)/8). Clamp before division to avoid negative truncation.
    int l=o.x+o.z+3,t=o.y-o.z+3;
    return {clamp(l,0,64*W)/8,clamp(t,0,64*H)/8,clamp(l+o.w,0,64*W)/8,
            clamp(t+o.h,0,64*H)/8,o.z};
}
template<class F> inline void visit(Rect r,F emit) {
    if (r.l>=r.r || r.t>=r.b) return;
    for(int y=r.t/8;y<=(r.b-1)/8;++y)
        for(int x=r.l/8;x<=(r.r-1)/8;++x)
            emit(y*W+x);
}
inline Rect local(Rect r,int t) {
    int x=(t%W)*8,y=(t/W)*8;
    return {max(0,r.l-x),max(0,r.t-y),min(8,r.r-x),min(8,r.b-y),r.z};
}
inline Word cover(Rect r) {
    Word col=Word((1u<<r.r)-(1u<<r.l))*0x0101010101010101ull;
    return col & (~Word(0)<<(8*r.t)) & (~Word(0)>>(8*(8-r.b)));
}
struct Ref {Cell tap; int low,high;};
inline Word blocks(const Ref &p,Rect r) {
    if(r.z>=p.high) return 0;
    Word bounds=cover(r);
    if(r.z<p.low) return bounds;
    auto v=fill16(r.z);
    return bounds&mask(_mm256_cmpgt_epi16(read16(p.tap,0),v),
                       _mm256_cmpgt_epi16(read16(p.tap,16),v),
                       _mm256_cmpgt_epi16(read16(p.tap,32),v),
                       _mm256_cmpgt_epi16(read16(p.tap,48),v));
}

template<bool depth,bool add>
inline void stamp(Cell &d,const Ref &p,Rect r) {
    const Vec xs=_mm256_setr_epi16(0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7);
    Vec x=_mm256_and_si256(_mm256_cmpgt_epi16(xs,fill16(r.l-1)),
                           _mm256_cmpgt_epi16(fill16(r.r),xs));
    Vec val=fill16(r.z);
    for(int j=r.t&~1;j<r.b;j+=2) {
        Vec keep=x;
        if(j<r.t) keep=_mm256_blend_epi32(keep,_mm256_setzero_si256(),15);
        if(j+1>=r.b) keep=_mm256_blend_epi32(keep,_mm256_setzero_si256(),240);
        Vec old=read16(d,8*j);
        if constexpr(depth) {
            Vec v=_mm256_blendv_epi8(fill16(32767),val,keep);
            write16(d,8*j,_mm256_min_epi16(old,v));
        } else {
            Vec hit=_mm256_and_si256(keep,_mm256_cmpgt_epi16(read16(p.tap,8*j),val));
            write16(d,8*j,add?_mm256_sub_epi16(old,hit):_mm256_add_epi16(old,hit));
        }
    }
}

struct Bits {
    Word plane[levels];
    template<bool add> inline void change(Word pending) {
        for(int i=0;i<levels && pending;i++) {
            Word old=plane[i];
            plane[i]^=pending;
            pending&=add?old:~old;
        }
        if(pending) throw runtime_error("counter range");
    }
    inline Word occupied() const {
        Word m=0;
        for(int k=0;k<levels;k++) m|=plane[k];
        return m;
    }
    int count(int k) const {
        int value=0;
        for(int i=0;i<levels;i++) value+=int((plane[i]>>k)&1)<<i;
        return value;
    }
};
enum Mode {Depth,Lists,Fused,Dense,Slice,Cached,Promote};
const vector<string> labels{"depth","lists","fused","dense","slice","cached","promote"};

struct Scratch {
    array<Cell,tiles> temp;
    array<Ref,tiles> refs;
    array<Bits,tiles> bits;
    array<Word,tiles> extra;
    array<bool,tiles> dirty;
    array<bool,objects> moved;
    array<Rect,objects> rects;
    array<int,tiles+1> cursor;
    // At most 31x26 texels plus partial edges, at most 5x5 touched tiles.
    // Reserve 6x6 to leave room and check the actual prefix sum.
    array<int,objects*36> ids;
    vector<Result> out=vector<Result>(tiles*frames);

    void prepare(const Input &src) {
        for(int t=0;t<tiles;t++) {
            auto p=src.planes[t];
            auto &r=refs[t];
            r.low=p.a+7*(min(0,p.dx)+min(0,p.dy));
            r.high=p.a+7*(max(0,p.dx)+max(0,p.dy));
            Vec x=_mm256_setr_epi16(0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7);
            Vec y=_mm256_blend_epi32(_mm256_setzero_si256(),fill16(p.dy),240);
            Vec row=_mm256_add_epi16(_mm256_mullo_epi16(x,fill16(p.dx)),_mm256_add_epi16(y,fill16(p.a)));
            for(int j=0;j<4;j++) {
                write16(r.tap,16*j,row);
                row=_mm256_add_epi16(row,fill16(2*p.dy));
            }
        }
    }

    template<Mode m,bool add> inline void update(Obj o) {
        auto rect=project(o);
        visit(rect,[&](int t){
            Rect r=local(rect,t);
            if constexpr(m==Dense || m==Depth)
                stamp<m==Depth,add>(temp[t],refs[t],r);
            else {
                auto hits=blocks(refs[t],r);
                if constexpr(m==Fused)
                    extra[t]|=hits;
                else {
                    bits[t].change<add>(hits);
                    if constexpr(m==Cached)
                        if(hits) dirty[t]=true;
                }
            }
        });
    }

    void bins(const Image &frame) {
        cursor.fill(0);
        for(int j=0;j<objects;j++) {
            rects[j]=project(frame.input[j]);
            visit(rects[j],[&](int t){cursor[t+1]++;});
        }
        for(int i=1;i<=tiles;i++) cursor[i]+=cursor[i-1];
        require(cursor[tiles]<=int(ids.size()),"bin size");
        for(int j=0;j<objects;j++)
            visit(rects[j],[&](int t){ids[cursor[t]++]=j;});
        int start=0;
        for(int t=0;t<tiles;t++) {
            Word hidden=0;
            for(int j=start;j<cursor[t];j++)
                hidden|=blocks(refs[t],local(rects[ids[j]],t));
            extra[t]=hidden;
            start=cursor[t];
        }
    }

    template<Mode m> void frame(const Input &src,int f) {
        auto &image=src.images[f];
        if constexpr(m==Depth) temp=image.base;
        if constexpr(m==Fused || m==Promote) extra.fill(0);
        if constexpr(m==Cached) dirty.fill(!f);
        if constexpr(m==Lists) bins(image);
        else for(int j=0;j<objects;j++) {
            auto now=image.input[j];
            if constexpr(m==Fused || m==Depth)
                update<m,true>(now);
            else if(!f)
                update<m,true>(now);
            else {
                auto old=src.images[f-1].input[j];
                if constexpr(m==Promote) {
                    if(!moved[j] && !now.same(old)) {
                        moved[j]=true;
                        update<m,false>(old);
                    }
                    if(moved[j]) update<Fused,true>(now);
                } else if(!now.same(old)) {
                    update<m,false>(old);
                    update<m,true>(now);
                }
            }
        }
        for(int t=0;t<tiles;t++) {
            auto &result=out[f*tiles+t];
            if constexpr(m==Cached) {
                if(!dirty[t] && sameBase(image.base[t],src.images[f-1].base[t])) {
                    result=out[(f-1)*tiles+t];
                    continue;
                }
            }
            Word v;
            if constexpr(m==Depth) v=baseMask(refs[t].tap,temp[t]);
            else {
                v=baseMask(refs[t].tap,image.base[t]);
                if constexpr(m==Lists || m==Fused || m==Promote) v&=~extra[t];
                if constexpr(m==Slice || m==Cached || m==Promote) v&=~bits[t].occupied();
                if constexpr(m==Dense) {
                    auto &d=temp[t];
                    auto zero=_mm256_setzero_si256();
                    v&=mask(_mm256_cmpeq_epi16(read16(d,0),zero),_mm256_cmpeq_epi16(read16(d,16),zero),
                            _mm256_cmpeq_epi16(read16(d,32),zero),_mm256_cmpeq_epi16(read16(d,48),zero));
                }
            }
            result={v,weight(v)};
        }
    }
};
