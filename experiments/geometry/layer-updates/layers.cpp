#include "kernels.hpp"
#include <memory>
using Clock=chrono::steady_clock;
using Tick=long long;
constexpr int rounds=5;

template<Mode m,bool audit>
__declspec(noinline) void solve(const Input &src,Scratch &s,const Truth &truth) {
    s.prepare(src);
    if constexpr(m==Slice || m==Cached || m==Promote) s.bits.fill(Bits{});
    if constexpr(m==Dense) s.temp.fill(Cell{});
    if constexpr(m==Promote) s.moved.fill(false);
    for(int f=0;f<frames;f++) {
        s.frame<m>(src,f);
        if constexpr(audit && (m==Dense || m==Cached || m==Slice))
            for(int t=0;t<tiles;t++)
                for(int k=0;k<64;k++) {
                    int n=m==Dense ? s.temp[t].v[k] : s.bits[t].count(k);
                    require(truth.hits[f*tiles+t].v[k]==n,"layer multiplicity");
                }
    }
}
using Fn=void (*)(const Input &,Scratch &,const Truth &);
template<bool audit> Fn method(Mode m) {
    switch (m) {
    case Depth: return solve<Depth,audit>;
    case Lists: return solve<Lists,audit>;
    case Fused: return solve<Fused,audit>;
    case Dense: return solve<Dense,audit>;
    case Slice: return solve<Slice,audit>;
    case Cached: return solve<Cached,audit>;
    case Promote: return solve<Promote,audit>;
    }
    throw runtime_error("method");
}
void validate(const Scratch &s,const Truth &truth) {
    for(int i=0;i<tiles*frames;i++) {
        auto a=s.out[i],b=truth.answer[i];
        if(a.taps!=b.taps || a.weight!=b.weight) {
            cerr<<i<<" got "<<a.taps<<" "<<a.weight<<" expected "<<b.taps<<" "<<b.weight<<"\n";
            throw runtime_error("wrong result");
        }
    }
}
void auditCase(const Case &c,const Input &src,const Truth &truth,Scratch &s) {
    for(int i=0;i<int(labels.size());i++) {
        fill(s.out.begin(),s.out.end(),Result{0,-1});
        method<true>(Mode(i))(src,s,truth);
        validate(s,truth);
    }
    array<Word,tiles> naive{};
    long long missed=0,binEntries=0,updates=0;
    for(int f=0;f<frames;f++) {
        auto &image=src.images[f];
        for(int j=0;j<objects;j++) {
            auto o=image.input[j];
            auto r=project(o);
            visit(r,[&](int){++binEntries;});
            auto alter=[&](Rect q,bool add) {
                visit(q,[&](int t) {
                    ++updates;
                    Word m=blocks(s.refs[t],local(q,t));
                    naive[t]=add ? naive[t]|m : naive[t]&~m;
                });
            };
            if(f) {
                auto old=src.images[f-1].input[j];
                if(old.same(o)) continue;
                alter(project(old),false);
            }
            alter(r,true);
        }
        for(int t=0;t<tiles;t++) {
            auto wrong=baseMask(s.refs[t].tap,image.base[t])&~naive[t];
            missed+=__popcnt64(wrong^truth.answer[f*tiles+t].taps);
        }
    }
    cout<<c.name<<","<<truth.moved<<","<<truth.added<<","<<truth.removed<<","<<truth.baseEdits
        <<","<<truth.layers<<","<<truth.ties<<","<<truth.peak<<","<<binEntries<<","<<updates
        <<","<<missed<<","<<truth.stale<<"\n";
}

int main(int argc,char **argv) try {
    require(argc==2,"check or seed");
    bool check=string(argv[1])=="check";
    mt19937 rng(check ? 41219 : stoul(argv[1]));
    auto s=make_unique<Scratch>();
    auto order=cases;
    shuffle(order.begin(),order.end(),rng);
    if(check) cout<<"case,changes,added,removed,base_edits,coverage,ties,peak,bin_visits,delta_visits,clear_errors,stale_errors\n";
    else cout<<"case,round,method,ns\n";
    for(auto &c : order) {
        Input src(c);
        Truth truth(src);
        if(check) {
            auditCase(c,src,truth,*s);
            continue;
        }
        vector<Mode> modes{Depth,Lists,Fused,Dense,Slice,Cached,Promote};
        for(int r=-2;r<rounds;r++) {
            shuffle(modes.begin(),modes.end(),rng);
            for(auto m : modes) {
                auto run=method<false>(m);
                auto begin=Clock::now();
                run(src,*s,truth);
                auto end=Clock::now();
                validate(*s,truth);
                if(r>=0)
                    cout<<c.name<<","<<r<<","<<labels[m]<<","
                        <<chrono::duration_cast<chrono::nanoseconds>(end-begin).count()<<"\n";
            }
        }
    }
    return 0;
} catch(const exception &e) {
    cerr<<e.what()<<"\n";
    return 1;
}
