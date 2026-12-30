#include "../shadow-reuse/device.hpp"
#include <numeric>

#ifdef FOUR
constexpr U tapsPerLoad = 4;
#else
constexpr U tapsPerLoad = 1;
#endif

const vector<string> entries{"direct", "wide", "plane", "widePlane", "rotate", "plain", "census"};
const vector<string> cases{"scattered", "burst", "grouped", "random", "repeat", "rough"};
struct Method {
    string id, kernel;
    U view, rotation;
};
vector<Method> methods() {
    vector<Method> m{{"direct", "direct", 0, 0},
                     {"wide", "wide", 5, 0},
                     {"plane", "plane", 0, 0},
                     {"widePlane", "widePlane", 5, 0}};
    for (U r = 0; r < 5; r++) {
        m.push_back({"p" + to_string(r), "rotate", r, r});
        m.push_back({"d" + to_string(r), "plain", r, r});
    }
    return m;
}

struct Case {
    string name;
    Data data;
    vector<U> perm;
    // For the ramp, active logical IDs are 0..31 in each block of 256.
    // Move complete queries as a unit only when constructing the fixture.
    Case(string scene) : name(scene), data(scene == "rough" ? Rough : Ramp, false, N), perm(N) {
        iota(perm.begin(), perm.end(), 0u);
        if (name == "scattered" || name == "burst") {
            for (U i = 0; i < N; i++) {
                U x = i % 256;
                perm[i] = i - x +
                          (name == "scattered" ? 8 * (x % 32) + x / 32
                                               : (x % 32) / 4 * 32 + 4 * (x / 32) + x % 4);
            }
        } else if (name == "random" || name == "repeat") {
            mt19937 rng(name == "random" ? 81577 : 77329);
            shuffle(perm.begin(), perm.end(), rng);
        }
        if (name != "grouped" && name != "rough") {
            Data src = data;
            for (U q = 0; q < N; q++) {
                U d = perm[q];
                data.rowInputs[d] = src.rowInputs[q];
                data.answer[d] = src.answer[q];
                for (U j = 0; j < 3; j++)
                    data.inputs[addr(d, 3) + 32 * j] = src.inputs[addr(q, 3) + 32 * j];
                for (U j = 0; j < 4; j++)
                    data.summary[addr(d, 4) + 32 * j] = src.summary[addr(q, 4) + 32 * j];
                for (U j = 0; j < 64; j++) {
                    int v = src.rowDepth[64 * q + j];
                    data.rowDepth[64 * d + j] = v;
                    data.depth[addr(d, 64) + 32 * j] = v;
                }
            }
        }
    }
    static U slot(U lane, U r) {
        U scale = 1u << r;
        return (lane / scale) + (lane % scale) * (32 / scale);
    }
    void upload(Device &g, const vector<VkDeviceSize> &offsets) {
        g.start();
        g.upload(0, 0, data.depth.data(), 64 * N);
        g.upload(1, 64 * N, data.inputs.data(), 3 * N);
        g.upload(2, 67 * N, data.summary.data(), 4 * N);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        g.submit();
        vector<int> map(64 * N);
        for (U r = 0; r < 6; r++) {
            if (r < 5) {
                U mask = 0;
                for (U l = 0; l < 32; l++)
                    mask |= 1u << slot(l, r);
                test(mask == 0xffffffffu, "slot collision");
            }
            for (U q = 0; q < N; q++) {
                for (U j = 0; j < 64; j++) {
                    U k = 4 * (addr(q, 16) + 32 * (j / 4)) + j % 4;
                    if (r != 5)
                        k = (q & ~31u) * 64 + 32 * tapsPerLoad * (j / tapsPerLoad) +
                            tapsPerLoad * slot(q % 32, r) + j % tapsPerLoad;
                    map[k] = data.rowDepth[64 * q + j];
                }
            }
            if (!r && tapsPerLoad == 1)
                test(map == data.depth, "identity layout mismatch");
            if (!r && tapsPerLoad == 4)
                for (U q = 0; q < N; ++q)
                    for (U i = 0; i < 64; ++i)
                        test(map[4 * (addr(q, 16) + 32 * (i / 4)) + i % 4] == data.rowDepth[64 * q + i],
                             "identity vector layout mismatch");
            g.start();
            g.upload(5, 0, map.data(), 64 * N, U(offsets[r] / 4));
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            g.submit();
        }
    }
    double run(Device &g, const Method &m, bool verify) {
        g.start();
        g.bind(m.view);
        if (m.kernel == "rotate" || m.kernel == "plain")
            vkCmdPushConstants(g.cb, g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &m.rotation);
        if (verify) {
            vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        g.dispatch(m.kernel);
        g.endTime();
        g.readback(3, g.bytes);
        g.submit();
        if (m.kernel != "census" && memcmp(g.ptr, data.answer.data(), g.bytes))
            throw runtime_error("wrong result " + name + " " + m.id);
        return g.elapsed();
    }
    void audit(Device &g) {
        run(g, {"audit", "census", 0, 0}, true);
        auto census = static_cast<const U *>(g.ptr);
        U hard = 0, partial = 0, full = 0, pattern = 0;
        U touches[5]{};
        for (U start = 0; start < N; start += 32) {
            U active = 0, flags = 0;
            U sectors[5]{};
            for (U lane = 0; lane < 32; lane++) {
                U q = start + lane;
                int result = proof(data, q, true);
                test(result < 0 || result == data.answer[q], "proof mismatch");
                if (result < 0) {
                    active++;
                    flags |= 1u << lane;
                    for (U r = 0; r < 5; r++)
                        sectors[r] |= 1u << (slot(lane, r) / (8 / tapsPerLoad));
                }
            }
            for (U lane = 0; lane < 32; lane++)
                test(census[start + lane] == 32 * 65536 + 2 * active + ((flags >> lane) & 1u),
                     "votes");
            if (!start)
                pattern = flags;
            hard += active;
            full += active == 32;
            partial += active != 0 && active != 32;
            for (U r = 0; r < 5; r++)
                touches[r] += (64 / tapsPerLoad) * __popcnt(sectors[r]);
        }
        cout << name << "," << accumulate(data.answer.begin(), data.answer.end(), 0ull) << ","
             << hard << "," << partial << "," << full << "," << pattern;
        for (U n : touches)
            cout << "," << n;
        cout << "\n";
    }
};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "check, stats or run launch");
    string op = argv[1];
    bool check = op == "check", stats = op == "stats";
    U launch = argc == 3 ? stoul(argv[2]) : 0;
    test(((check || stats) && argc == 2) || (op == "run" && launch >= 1 && launch <= 6), "mode");
    vector<VkDeviceSize> offsets;
    for (U i = 0; i < 6; i++)
        offsets.push_back(((i + launch) % 6) * 64 * Device::bytes);
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(1, entries, 6, stats, offsets);
    if (stats)
        return 0;
    if (check)
        cout << "scene,sum,hard,partial,full,first_mask,s0,s1,s2,s3,s4\n";
    else
        cout << "scene,round,method,us\n";
    mt19937 rng(27297 + launch);
    auto todo = cases;
    auto menu = methods();
    shuffle(todo.begin(), todo.end(), rng);
    for (auto name : todo) {
        Case sample(name);
        sample.upload(g, offsets);
        for (int round = 0; round < (check ? 1 : 32); round++) {
            g.start();
            g.bind();
            for (int j = 0; j < 32; j++) {
                g.dispatch("direct");
                g.sync();
            }
            g.submit();
        }
        if (check) {
            sample.audit(g);
            for (auto &m : menu)
                sample.run(g, m, true);
        } else {
            for (int r = -2; r < 9; r++) {
                shuffle(menu.begin(), menu.end(), rng);
                for (auto &m : menu) {
                    double us = sample.run(g, m, false);
                    if (r >= 0)
                        cout << name << "," << r << "," << m.id << "," << setprecision(12) << us
                             << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
