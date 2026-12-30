#pragma once
#include <set>
vector<int> thresholdsFor(int scene) {
    set<int> all;
    for(int level:levels[scene])
        for(int i=45;i<=84;i++) all.insert(i+level);
    return vector<int>(all.begin(),all.end());
}
vector<int> rankTable(int scene) {
    auto values=thresholdsFor(scene);
    test(values.size()<=255,"rank overflows one byte");
    vector<int> rank(4096);
    for(int h=0;h<4096;h++)
        rank[h]=int(lower_bound(values.begin(),values.end(),h)-values.begin());
    return rank;
}
void checkRanks(const Reference &ref,int scene,int source,const U *words) {
    auto table=rankTable(scene);
    for(int i=0;i<Z*Z;i++) {
        int h=floorDepth(i%Z,i/Z)-ref.depth[i];
        test(0<=h && h<4096,"caster height");
        if(source==7) test(int((words[i/2]>>(16*(i%2)))&65535)==h,"height pair");
        else test(int((words[i/4]>>(8*(i%4)))&255)==table[h],"rank");
    }
}

// Deliberately saturate both arguments to seven bits. Count wrong PCF
// numerators, including partial errors that could vanish after quantization.
U wrongSeven(const Reference &ref,int scene,int t) {
    auto ranks=rankTable(scene);
    for(int &r:ranks) r=min(r,127);
    vector<int> code(Z*Z);
    for(int i=0;i<Z*Z;i++) code[i]=ranks[floorDepth(i%Z,i/Z)-ref.depth[i]];
    int misses=0;
    #pragma omp parallel for num_threads(4) reduction(+:misses)
    for(int q=0;q<S*S;q++) {
        Projection p(q%S,q/S,scene,t);
        int x=p.u/16-3,y=p.v/16-3,fx=p.u%16,fy=p.v%16;
        U sum=0;
        int base=floorDepth(x,y)-p.threshold();
        for(int j=0;j<8;j++) {
            U row=0;
            for(int i=0;i<8;i++)
                if(code[x+i+(y+j)*Z]<=ranks[base+3*i+2*j])
                    row+=i==0?16-fx:i==7?fx:16;
            sum+=row*(j==0?16-fy:j==7?fy:16);
        }
        misses+=sum!=ref.visible[q];
    }
    return U(misses);
}
