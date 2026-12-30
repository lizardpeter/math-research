#include "../depth-textures/field.hpp"
#include <numeric>

const vector<string> paths{"direct","wide","record","recordWide","index","indexWide"};
const vector<string> fields{"open","contact","repeat"};
struct Case {
    string kind;
    U width;
};

// The same sequence of group IDs is used at every stride.
vector<Case> layouts() {
    vector<Case> cases;
    for (U w : {1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096})
        for (string name : {"stride","groups"})
            cases.push_back({name,w});
    for (U w : {32,128,512,1024,4096,16384,131072})
        cases.push_back({"random",w});
    return cases;
}

vector<U> permutation(const Case &c, U seed) {
    vector<U> ids(N);
    iota(ids.begin(),ids.end(),0u);
    mt19937 rng(seed);
    if (c.kind == "random") {
        for (U i = 0; i < N; i += c.width)
            shuffle(ids.begin()+i,ids.begin()+i+c.width,rng);
    } else {
        vector<U> groups(N/32);
        iota(groups.begin(),groups.end(),0u);
        if (c.kind == "groups")
            shuffle(groups.begin(),groups.end(),rng);
        for (U i = 0; i < N; i++) {
            U g = groups[i/32];
            U base = (g/c.width)*32*c.width;
            ids[i] = base + (i % 32)*c.width + g%c.width;
        }
    }
    return ids;
}

struct Input {
    vector<Query> permuted;
    vector<U> original;

    Input(const Field &f, const Case &c) : permuted(N), original(permutation(c, f.seed+9001)) {
        vector<bool> used(N,false);
        for (U i = 0; i < N; ++i) {
            U id = original[i];
            test(id < N && !used[id], "Non-bijective input");
            used[id] = true;
            auto q = f.inputs[id];
            test(U((q.cy() >> 4)*1024 + (q.cx() >> 1)) == id && q.phase < 256,
                 "Only the known grid can use address placement");
            permuted[i] = q;
        }
    }

    void upload(Atlas &a) const {
        a.start();
        a.upload(0,0,permuted.data(),4*N);
        a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        a.submit();
    }

    void census(const string &scene, const Case &c, const Census &ref) const {
        vector<int> tag32(Atlas::tiles,-1), tag256(Atlas::tiles,-1);
        U blocks = 0, regional = 0, active = 0, needed = 0;
        for (U start = 0; start < N; start += 32) {
            bool busy = false;
            for (U i = start; i < start+32; ++i) {
                bool fallback = ref.route[1][original[i]] == 2;
                needed += fallback;
                busy |= fallback;
                auto q = permuted[i];
                int x = q.cx(), y = q.cy();
                for (int j = max(y-3,y & ~1023)/8; j <= min(y+4,y | 1023)/8; j++)
                    for (int h = max(x-3,x & ~1023)/8; h <= min(x+4,x | 1023)/8; h++) {
                        int t = j*256+h;
                        if (tag32[t] != int(i/32)) {
                            ++blocks;
                            tag32[t] = int(i/32);
                        }
                        if (tag256[t] != int(i/256)) {
                            ++regional;
                            tag256[t] = int(i/256);
                        }
                    }
            }
            active += busy;
        }
        cout << scene << "," << c.kind << "," << c.width << "," << needed << "," << active
             << "," << blocks << "," << regional << "\n";
    }

    void checkOrder(Atlas &a, U path) const {
        a.start();
        a.readback(0,32*N);
        a.submit();
        auto base = static_cast<const U *>(a.ptr);
        test(memcmp(base,permuted.data(),16*N) == 0, "Input changed");
        auto p = base+4*N;
        for (U i = 0; i < N; ++i) {
            U id = original[i];
            if (path == 2) {
                Query q = permuted[i];
                q.phase |= i << 8;
                test(!memcmp(p + 4*id, &q, 16), "Record changed");
            } else
                test(p[id] == i, "Index changed");
        }
    }
};

double execute(Atlas &a, U m, const Input &x, const Census &ref, bool checking) {
    a.start();
    if (checking) {
        vkCmdFillBuffer(a.cb,a.bufs[0].id,16*N,16*N,0);
        for (U j : {1,2,3})
            vkCmdFillBuffer(a.cb,a.bufs[j].id,0,VK_WHOLE_SIZE,0xffffffff);
        a.barrier(Atlas::TR, Atlas::CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    a.beginTime();
    a.bindAll();
    if (m >= 2) {
        a.runShader(m < 4 ? "placeRecord" : "placeIndex",N);
        a.sync();
    }
    if (m % 2) {
        a.runShader("build",Atlas::tiles);
        a.sync();
        a.runShader("extend",Atlas::tiles);
        a.sync();
    }
    a.runShader(paths.at(m),N);
    a.endTime();
    if (checking)
        a.readback(3,4*N);
    a.submit();
    double us = a.elapsed();
    if (checking) {
        auto p = static_cast<const float *>(a.ptr);
        for (U i = 0; i < N; ++i)
            test(p[i] == ref.target[x.original[i]], "Changed output or wrong destination");
        if (m == 2 || m == 4)
            x.checkOrder(a,m);
    }
    return us;
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "Use check, stats or run seed");
    string mode = argv[1];
    bool stats = mode == "stats", check = mode == "check";
    test((argc == 2 && (stats || check)) || (argc == 3 && mode == "run"), "Arguments");
    vector<string> kernels = paths;
    for (auto name : {"build","extend","placeRecord","placeIndex"})
        kernels.push_back(name);
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Atlas a(kernels,stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,kind,width,unresolved,busy,blocks32,blocks256\n";
    else
        cout << "scene,kind,width,round,method,us\n";
    mt19937 rng(check ? 19937 : stoul(argv[2]));
    auto order = fields;
    shuffle(order.begin(),order.end(),rng);
    for (auto &scene : order) {
        Field f(scene,check);
        f.upload(a);
        Census ref;
        if (check)
            ref = f.oracle(7);
        auto cases = layouts();
        shuffle(cases.begin(),cases.end(),rng);
        for (const auto &c : cases) {
            Input x(f,c);
            x.upload(a);
            if (check)
                x.census(scene,c,ref);
            vector<U> methods{0,1,2,3,4,5};
            for (int r = check ? 0 : -2; r < (check ? 1 : 7); r++) {
                shuffle(methods.begin(),methods.end(),rng);
                for (auto m : methods) {
                    double us = execute(a,m,x,ref,check);
                    if (!check && r >= 0)
                        cout << scene << "," << c.kind << "," << c.width << "," << r << ","
                             << paths[m] << "," << setprecision(12) << us << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
