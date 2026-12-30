#include "../../rendering/directional-reuse/gate.hpp"

#if STRESS
#include "stress.hpp"
#endif

constexpr int frames = 8;
constexpr U span = 512; // uints per frame for indirect launches and region lists
const vector<string> paths = {"smooth", "steps", "cycle", "wipe", "slide", "mosaic", "burst", "dust"};
const vector<string> methods = {"direct", "corners", "lines",  "known",
                                "ready",  "readyR",  "choose", "regions"};
const string entry[3] = {"direct", "share", "lines"};

vector<Input> frame(string path, int p) {
    if (path == "smooth" || path == "steps" || path == "wipe")
        return generate(path, p);
    if (path == "cycle") {
        const string names[] = {"smooth", "ripples", "steps", "rings",
                                "spikes", "rotate",  "cross", "patch"};
        return generate(names[p], p);
    }
    if (path == "burst")
        return generate(p == 5 ? "cross" : (p < 5 ? "smooth" : "rings"), p);
    auto in = generate("smooth", p);
    if (path == "dust") {
        mt19937 rng(80191 + p);
        for (auto &q : in)
            if (rng() % 1024 < U(1 << p))
                q.h += 27000;
        return in;
    }
    auto waves = generate("rotate", p), busy = generate("cross", p);
    for (int k = 0; k < pixels; k++) {
        int x = k % W, y = k / W;
        int band =
            path == "slide" ? ((x + 93 * p) % W) * 3 / W : ((x + 11 * p) / 161 + (y + 7 * p) / 115) % 3;
        if (band != 0)
            in[k] = band == 1 ? waves[k] : busy[k];
    }
    return in;
}

struct Plan {
    int global = -1;
    int mode[64]{};
    int count[3]{};
};
int best(int c, int l, int n) {
    int box = 162 * n + 68 * c, lines = 220 * n + 75 * l;
    return min(box, lines) >= 270 * n ? 0 : (box <= lines ? 1 : 2);
}
Plan predict(const Input *in, int p) {
    Plan plan;
    int allC = 0, allL = 0;
    for (int r = 0; r < 64; r++) {
        U z = U(r * 8 + p + 1) * 2654435761u;
        int c = 0, l = 0;
        for (int s = 0; s < 4; s++) {
            int t = int(((z ^ (z >> 16)) + 17 * s) % 64);
            int start = (r / 8 * 64 + t / 4 * 4) * W + r % 8 * 128 + t % 4 * 32;
            bool box[4]{}, lines[3]{};
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 32; x++) {
                    int k = start + y * W + x;
                    int a = x % 4, b = y;
                    int group = min(a, 3 - a) + 2 * min(b, 3 - b);
                    if (group && !eligible(k, in, 8, true))
                        box[group] = true;
                    bool row = alongRow(k, in);
                    int i = row ? a : b;
                    if (i > 0 && i < 3 && !lineGate(k, in, i, row ? 1 : W, true))
                        lines[i] = true;
                }
            c += box[1] + box[2] + box[3];
            l += lines[1] + lines[2];
            if (!s) {
                allC += c;
                allL += l;
            }
        }
        plan.mode[r] = best(c, l, 4);
        ++plan.count[plan.mode[r]];
    }
    plan.global = best(allC, allL, 64);
    return plan;
}

struct Stream {
    Device &g;
    vector<Input> in;
    Plan plan[frames];
    Stream(Device &gpu, string name, bool check) : g(gpu) {
        in.reserve(frames * pixels);
        for (int p = 0; p < frames; p++) {
#if STRESS
            auto data = stressFrame(name, p);
#else
            auto data = frame(name, p);
#endif
            in.insert(in.end(), data.begin(), data.end());
        }
        g.start();
        g.upload(0, 0, in.data(), 2 * pixels * frames);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        for (int p = 0; p < frames; p++) {
            g.bind(p, p + 1);
            select(false);
            g.sync();
            select(true);
        }
        g.readback(3, span * frames * 4);
        g.submit();

        // Only the known and preselected controls use information from here.
        // Timed selectors read the current surface and rebuild their commands.
        auto *result = static_cast<const U *>(g.ptr);
        for (int p = 0; p < frames; p++) {
            auto *cmd = result + span * p;
            int found = 0;
            for (int m = 0; m < 3; m++) {
                if (cmd[3 * m + 2]) {
                    plan[p].global = m;
                    found++;
                }
            }
            test(found == 1, "expected one global route");
            if (!check)
                continue;
            auto expected = predict(in.data() + p * pixels, p);
            test(plan[p].global == expected.global, "global decision mismatch");
            bool seen[64]{};
            for (int m = 0; m < 3; m++) {
                test(cmd[3 * m] == (m ? 32 : 64) && cmd[3 * m + 1] == (m ? 128 : 64) &&
                         cmd[3 * m + 2] == U(m == expected.global),
                     "global extent");
                test(cmd[256 + 3 * m] == (m ? 4 : 8) && cmd[257 + 3 * m] == (m ? 16 : 8) &&
                         cmd[258 + 3 * m] == U(expected.count[m]),
                     "local extent");
                for (int j = 0; j < expected.count[m]; j++) {
                    U id = cmd[256 + 16 + 64 * m + j];
                    test(id < 64 && !seen[id] && expected.mode[id] == m, "bad region list");
                    seen[id] = true;
                }
            }
            test(count(seen, seen + 64, true) == 64, "missing region");
            plan[p] = expected;
        }
    }
    void bind(const string &key) {
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(key));
    }
    void select(bool regions) {
        string ext = regions ? "R" : "G";
        bind("probe" + ext);
        vkCmdDispatch(g.cb, regions ? 256 : 64, 1, 1);
        g.sync();
        bind("pick" + ext);
        vkCmdDispatch(g.cb, 1, 1, 1);
        g.barrier(g.CS, g.CS | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    }
    void dispatch(int p, int method) {
        g.bind(p, p + 1);
        if (method <= 3) {
            int m = method == 3 ? plan[p].global : method;
            bind(entry[m] + "G");
            vkCmdDispatch(g.cb, m ? 32 : 64, m ? 128 : 64, 1);
            return;
        }
        bool regions = method == 5 || method == 7;
        if (method >= 6)
            select(regions);
        for (int m = 0; m < 3; m++) {
            if (m)
                g.sync();
            bind(entry[m] + (regions ? "R" : "G"));
            vkCmdDispatchIndirect(g.cb, g.bufs[3].id, 4ull * (p * span + (regions ? 256 : 0) + 3 * m));
        }
    }
    double measure(int method, int phase, bool check) {
        g.start();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[1].id, 0, sizeof(Output) * pixels * frames, 0xffffffffu);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        if (phase == frames) {
            for (int p = 0; p < frames; p++) {
                if (p)
                    g.sync();
                dispatch(p, method);
            }
        } else
            dispatch(phase, method);
        g.endTime();
        if (check)
            g.readback(1, sizeof(Output) * pixels * frames);
        g.submit();
        return g.elapsed();
    }
    void verify(string name) {
        // Use all three fixed outputs as an independent check on routing.
        vector<vector<Output>> fixed(3, vector<Output>(frames * pixels));
        for (int m = 0; m < 3; m++) {
            measure(m, frames, true);
            memcpy(fixed[m].data(), g.ptr, sizeof(Output) * pixels * frames);
        }
        double rgb[frames]{}, diffuse[frames]{}, gloss[frames]{};
        int reused[3][frames]{};
        for (int p = 0; p < frames; p++) {
            auto *data = in.data() + p * pixels;
            auto ref = reference(vector<Input>(data, data + pixels), 8, p);
            for (int k = 0; k < pixels; k++) {
                bool row = alongRow(k, data);
                bool use[] = {false, eligible(k, data, 8, true),
                              lineGate(k, data, row ? k % 4 : k / W % 4, row ? 1 : W, true)};
                for (int m = 0; m < 3; m++) {
                    auto &out = fixed[m][p * pixels + k];
                    test(use[m] == signbit(out.tag), "wrong fixed decision");
                    reused[m][p] += use[m];
                    double s = abs(out.tag);
                    test(isfinite(s) && s == fixed[0][p * pixels + k].tag, "gloss changed");
                    gloss[p] = max(gloss[p], abs(s - ref[k].gloss));
                    for (int ch = 0; ch < 3; ch++) {
                        double v = out.rgb[ch], w = 1 - .25 * ch;
                        test(isfinite(v), "nonfinite color");
                        rgb[p] = max(rgb[p], abs(v - ref[k].diffuse[ch] - w * ref[k].gloss));
                        diffuse[p] = max(diffuse[p], abs(v - ref[k].diffuse[ch] - w * s));
                    }
                }
            }
            test(rgb[p] <= 5e-5 && diffuse[p] <= 3.2e-5 && gloss[p] <= 1.8e-5, "error budget");
        }
        for (int m = 3; m < 8; m++) {
            measure(m, frames, true);
            const auto *out = static_cast<const Output *>(g.ptr);
            for (int p = 0; p < frames; p++)
                for (int k = 0; k < pixels; k++) {
                    int r = k / W / 64 * 8 + k % W / 128;
                    int route = m == 5 || m == 7 ? plan[p].mode[r] : plan[p].global;
                    auto j = p * pixels + k;
                    test(!memcmp(&out[j], &fixed[route][j], sizeof(Output)), "routed output mismatch");
                }
        }
        for (int p = 0; p < frames; p++) {
            cout << name << "," << p << "," << plan[p].global;
            for (auto n : plan[p].count)
                cout << "," << n;
            cout << "," << reused[1][p] << "," << reused[2][p] << "," << rgb[p] << "," << diffuse[p]
                 << "," << gloss[p] << "\n";
        }
    }
};

// Each phase has a descriptor view of disjoint input, output, votes and commands.
void views(Device &g) {
    VkDeviceSize sizes[] = {pixels * sizeof(Input), pixels * sizeof(Output), 1024, span * 4};
    for (U p = 0; p < frames; p++)
        for (U j = 0; j < 4; j++) {
            test(sizes[j] % g.prop.limits.minStorageBufferOffsetAlignment == 0, "offset alignment");
            VkDescriptorBufferInfo b{g.bufs[j].id, p * sizes[j], sizes[j]};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = g.sets[p];
            w.dstBinding = j;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &b;
            vkUpdateDescriptorSets(g.dev, 1, &w, 0, nullptr);
        }
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "use check, stats or run seed");
    string task = argv[1];
    bool check = task == "check", stats = task == "stats";
    test(((check || stats) && argc == 2) || (task == "run" && argc == 3), "arguments");
    vector<string> names;
    for (string method : {"direct", "share", "lines", "probe", "pick"})
        for (auto ext : {"G", "R"})
            names.push_back(method + ext);
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(44, names, frames, stats, vector<VkDeviceSize>(frames, 0), true);
    if (stats)
        return 0;
    views(g);
    cout << setprecision(10);
    if (check)
        cout << "path,phase,mode,direct_regions,corner_regions,line_regions,corner_reuse,line_reuse,"
                "rgb_err,diffuse_err,gloss_err\n";
    else
        cout << "path,phase,round,method,total_us\n";
    mt19937 rng(check ? 0 : stoul(argv[2]));
#if STRESS
    auto order = stressPaths;
#else
    auto order = paths;
#endif
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    for (auto &path : order) {
        Stream stream(g, path, check);
        if (check) {
            stream.verify(path);
            continue;
        }
        vector<int> phases = {0, 1, 2, 3, 4, 5, 6, 7, frames};
        vector<int> schedule = {0, 1, 2, 3, 4, 5, 6, 7};
        shuffle(phases.begin(), phases.end(), rng);
        for (auto p : phases)
            for (int round = -2; round < 7; round++) {
                shuffle(schedule.begin(), schedule.end(), rng);
                for (auto m : schedule) {
                    double t = stream.measure(m, p, false);
                    if (round >= 0)
                        cout << path << "," << p << "," << round << "," << methods[m] << "," << t
                             << "\n";
                }
            }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
