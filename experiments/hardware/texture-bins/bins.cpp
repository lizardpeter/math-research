#include "../depth-textures/field.hpp"
#include <numeric>

#ifdef FINE
const vector<U> shifts{3,4,5};
#else
const vector<U> shifts{5,6,7};
#endif
const vector<string> fields{"ordered","shuffled","contact","repeat","patches","skew","hot"};
struct Case {
    U shift;
    U rank;
    bool proof;
    string name() const {
        if (!shift) return proof ? "wide" : "direct";
        return string(rank == 2 ? "wave" : rank ? "rank" : "twice") + to_string(1u<<shift) + (proof ? "Wide" : "");
    }
    string suffix() const {return to_string(shift)+(rank == 2 ? "W" : rank ? "R" : "A");}
};

vector<Case> variants() {
    vector<Case> result{{0,false,false},{0,false,true}};
    for (U shift : shifts)
        for (U keep : {0,1,2})
            for (bool proof : {false,true})
                result.push_back({shift,keep,proof});
    return result;
}

U address(const Query &q, U shift) {
    return (q.cx()>>shift)+(q.cy()>>shift)*(2048>>shift);
}
struct Input {
    Field f;
    vector<U> truth;
    Input(const string &name, bool check) : f(name == "repeat" ? "repeat" : "open", check) {
        mt19937 rng(f.seed + 21693);
        for (U i = 0; i < N; i++) {
            int x = 4*(i%512)+rng()%4;
            int y = 8*(i/512)+rng()%8;
            if (name == "hot" || (name == "skew" && (i&3))) {
                x = 1040+rng()%16;
                y = 1040+rng()%16;
            }
            if (name == "patches") {
                int k = rng()%8;
                x = 128+512*(k%4)+rng()%128;
                y = 384+1024*(k/4)+rng()%128;
            }
            // Multiple receivers may hit the same texel with different
            // comparison values and phases. They cannot be deduplicated.
            if (i%4 == 1) {
                x = f.inputs[i-1].cx();
                y = f.inputs[i-1].cy();
            }
            int dx = int(rng()%31)-15, dy = int(rng()%31)-15;
            int sign = (rng()&1) ? 1 : -1;
            int small = int(rng()%89)-44;
            int slack = name == "contact" || ((x/32 + y/32)&7) == 0 ? small : 400*sign;
            int raw = f.get(x,y)+max(abs(dx),abs(dy))+slack;
            f.inputs[i] = {Field::coord(x,dx),Field::coord(y,dy),U(raw),rng()&255u};
        }
        if (name != "ordered")
            shuffle(f.inputs.begin(),f.inputs.begin()+N,rng);
        if (!check)
            return;
        truth.resize(N);
        vector<bool> seen(Atlas::pixels);
        U duplicates = 0, mixed = 0, unresolved = 0;
        for (U i = 0; i < N; ++i) {
            auto q = f.inputs[i];
            U texel = q.cx()+q.cy()*2048;
            duplicates += seen[texel];
            seen[texel] = true;
            truth[i] = f.filter(q,7,true);
            mixed += truth[i]>0 && truth[i]<49*256;
            int x = max(q.cx()-3, q.cx() & ~1023), y = max(q.cy()-3,q.cy() & ~1023);
            unresolved += f.wide[(x>>3)+(y>>3)*256].proof(q.z()) == 2;
        }
        for (U s : shifts) {
            vector<U> sizes(Atlas::pixels >> (2*s));
            for (U i = 0; i < N; i++)
                sizes[address(f.inputs[i],s)]++;
            U atomics = 0;
            for (U i = 0; i < N; i += 32) {
                U first = address(f.inputs[i],s);
                atomics++;
                for (U j = i+1; j < i+32; j++)
                    atomics += address(f.inputs[j],s) != first;
            }
            cout << name << "," << (1u<<s) << "," << duplicates << "," << mixed << "," << unresolved
                 << "," << count(sizes.begin(),sizes.end(),0) << ","
                 << *max_element(sizes.begin(),sizes.end()) << "," << atomics << "\n";
        }
    }
    void verify(Atlas &a, Case c) const {
        auto p = static_cast<const float *>(a.ptr);
        for (U i = 0; i < N; i++)
            test(p[i] == truth[i], "Bad output or return order");
        if (!c.shift)
            return;
        a.start();
        a.readback(0,20*N);
        a.submit();
        auto src = static_cast<const U *>(a.ptr);
        test(memcmp(src,f.inputs.data(),16*N) == 0,"Input changed");
        vector<bool> seen(N,false);
        U prev = 0;
        for (U i = 0; i < N; i++) {
            U id = src[4*N+i];
            test(id < N && !seen[id],"Missing or repeated index");
            seen[id] = true;
            U k = address(f.inputs[id],c.shift);
            test(k >= prev,"Out of order");
            prev = k;
        }
    }
};

// Buffers 1 and 2 hold the histogram and rank temporarily. The optional
// min/max pass may reuse them once placement has finished.
double execute(Atlas &a, const Input &x, Case c, bool check) {
    a.start();
    if (check) {
        vkCmdFillBuffer(a.cb,a.bufs[0].id,16*N,4*N,0xffffffff);
        vkCmdFillBuffer(a.cb,a.bufs[2].id,0,VK_WHOLE_SIZE,0);
        vkCmdFillBuffer(a.cb,a.bufs[3].id,0,VK_WHOLE_SIZE,0xffffffff);
        a.barrier(Atlas::TR,Atlas::CS,VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    }
    a.beginTime();
    a.bindAll();
    if (c.shift) {
        U bins = Atlas::pixels >> (2*c.shift);
        vkCmdFillBuffer(a.cb,a.bufs[1].id,0,bins*4,0);
        a.barrier(Atlas::TR,Atlas::CS,VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        a.runShader("count"+c.suffix(),N);
        a.sync();
#ifdef FINE
        // runShader dispatches n/128 groups. These scan kernels have 256 threads.
        a.runShader("offset"+to_string(c.shift),bins/2);
        a.sync();
        a.runShader("upper"+to_string(c.shift),128);
#else
        a.runShader("offset"+to_string(c.shift),128); // one 256-thread group
#endif
        a.sync();
        a.runShader("place"+c.suffix(),N);
        a.sync();
    }
    if (c.proof) {
        a.runShader("build",Atlas::tiles);
        a.sync();
        a.runShader("extend",Atlas::tiles);
        a.sync();
    }
    a.runShader(c.shift ? (c.proof ? "indexWide" : "index") :
                           (c.proof ? "wide" : "direct"),N);
    a.endTime();
    if (check)
        a.readback(3,4*N);
    a.submit();
    double us = a.elapsed();
    if (check)
        x.verify(a,c);
    return us;
}

int main(int argc,char **argv) try {
    test(argc == 2 || argc == 3,"Use check, stats or run seed");
    string mode = argv[1];
    bool check = mode == "check", stats = mode == "stats";
    test((argc == 2 && (check || stats)) || (argc == 3 && mode == "run"),"Arguments");
    vector<string> kernels{"build","extend","direct","wide","index","indexWide"};
    auto methods = variants();
    for (auto c : methods)
        if (c.shift && !c.proof) {
            kernels.push_back("count"+c.suffix());
            kernels.push_back("place"+c.suffix());
            if (!c.rank) {
                kernels.push_back("offset"+to_string(c.shift));
#ifdef FINE
                kernels.push_back("upper"+to_string(c.shift));
#endif
            }
        }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a(kernels,stats);
    if (stats) return 0;
    if (check) cout << "scene,width,duplicates,mixed,unresolved,empty,peak,model_atomics\n";
    else cout << "scene,round,method,us\n";
    mt19937 rng(check ? 8941 : stoul(argv[2]));
    auto order = fields;
    shuffle(order.begin(),order.end(),rng);
    for (auto &name : order) {
        Input x(name,check);
        x.f.upload(a);
        for (int r = -2; r < (check ? 0 : 7); r++) {
            shuffle(methods.begin(),methods.end(),rng);
            for (auto c : methods) {
                double t = execute(a,x,c,check);
                if (r >= 0)
                    cout << name << "," << r << "," << c.name() << "," << setprecision(12) << t << "\n";
            }
        }
    }
    return 0;
} catch (const exception &error) {
    cerr << error.what() << "\n";
    return 1;
}
