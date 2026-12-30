#include "solver.hpp"

int main(int argc,char **argv) try {
    require(argc==2,"pass check or a timing seed");
    bool check=string(argv[1])=="check";
    mt19937 rng(check ? 8137 : stoul(argv[1]));
    vector<int> menu(methods.size());
    iota(menu.begin(),menu.end(),0);
    auto order=traces;
    shuffle(order.begin(),order.end(),rng);
    if(check) cout<<"scene,n,tick,contacts,smallest,largest\n";
    else cout<<"scene,round,method,ns,p95_ns,peak_ns,builds,exceptions,largest,visits,budget_sum,priced\n";
    for(auto s:order) {
        Path path(s);
        vector<Pairs> truth(ticks);
        for(int t=0;t<ticks;t++) {
            auto &p=path.frames[t];
            auto &gold=truth[t];
            gold=path.sweep(p);
            if(check) {
                path.verify(p,gold);
                if(!t || t%13==6)
                    require(binary_search(gold.begin(),gold.end(),key(37*t%s.n,(37*t+1)%s.n)),
                            "closed-boundary contact");
                auto &r=path.radius.v[0];
                cout<<s.name<<","<<s.n<<","<<t<<","<<gold.size()<<","
                    <<*min_element(r.begin(),r.end())<<","<<*max_element(r.begin(),r.end())<<"\n";
            }
        }
        Solver g(path);
        for(int r=-2;r<(check?0:5);r++) {
            shuffle(menu.begin(),menu.end(),rng);
            for(int m:menu) {
                array<long long,ticks> latency;
                auto start=Clock::now();
                g.reset();
                for(int t=0;t<ticks;t++) {
                    auto before=Clock::now();
                    g.tick(t,Rule(m));
                    latency[t]=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-before).count();
                }
                auto ns=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
                for(int t=0;t<ticks;t++) {
                    auto &pairs=g.result[t];
                    sort(pairs.begin(),pairs.end());
                    if(pairs!=truth[t]) {
                        cerr<<s.name<<" "<<methods[m]<<" "<<t<<" "<<pairs.size()<<" vs "<<truth[t].size()<<"\n";
                        throw runtime_error("pair identity");
                    }
                }
                sort(latency.begin(),latency.end());
                if(r>=0) {
                    auto &v=g.info;
                    cout<<s.name<<","<<r<<","<<methods[m]<<","<<ns<<","<<latency[60]<<","
                        <<latency.back()<<","<<v.builds<<","<<v.exceptions<<","<<v.peak
                        <<","<<v.visits<<","<<v.budgets<<","<<v.charged<<"\n";
                }
            }
        }
    }
    return 0;
} catch(const exception &e) {
    cerr<<e.what()<<"\n";
    return 1;
}
