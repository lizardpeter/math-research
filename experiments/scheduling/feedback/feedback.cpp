#include "../../rendering/directional-reuse/gate.hpp"

constexpr int frames = 8;
constexpr U span = 512;
enum Method { Direct, Corners, Meter, Fresh, Hold4, Hold8, Stop, Wake4, Retry, Count };
const vector<string> methods{"direct", "corners", "meter", "fresh", "hold4",
                             "hold8",  "stop",    "wake4", "retry"};
const vector<string> paths{"smooth", "cross", "blink", "block4", "early", "late",
                           "back2",  "back5", "flash", "dip",    "grain", "pulse"};

vector<Input> surfaceFor(const string &name, int p) {
    if (name == "back2" || name == "back5")
        return generate(p < name.back() - '0' ? "cross" : "smooth", p);
    if (name == "flash")
        return generate(p == 1 ? "cross" : "smooth", p);
    if (name == "dip")
        return generate(p >= 2 && p <= 4 ? "cross" : "smooth", p);
    if (name == "blink")
        return generate(p % 2 ? "cross" : "smooth", p);
    if (name == "block4")
        return generate(p >= 4 ? "cross" : "smooth", p);
    if (name == "early")
        return generate(p >= 3 ? "cross" : "smooth", p);
    if (name == "late")
        return generate(p >= 5 ? "cross" : "smooth", p);
    if (name == "grain") {
        auto in = generate("smooth", p);
        mt19937 rng(177139 + p);
        for (auto &v : in)
            if (rng() % 4096 < U(2 + 3 * p))
                v.h += 27000;
        return in;
    }

    if (name == "pulse") {
        auto in = generate("smooth", p), hard = generate("cross", p);
        int cuts[] = {1, 2, 9, 26, 8, 5, 1, 23};
        for (int y = 0; y < 128; y++)
            for (int x = 0; x < 32; x++)
                if ((x + 3 * p + y / 16) % 32 < cuts[p])
                    for (int j = 0; j < 4; j++) {
                        int k = (y * 4 + j) * W + x * 32;
                        copy_n(hard.begin() + k, 32, in.begin() + k);
                    }
        return in;
    }
    return generate(name, p);
}

U seedOf(int launch) { return 208367u + 79999u * launch; }
U sample(int r, int p, U seed) {
    U x = (r * 8 + p + 1) ^ (seed * 0x9e3779b9u);
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return (x ^ (x >> 16)) & 63u;
}
int refresh(int m, int p) {
    if (m == Hold4 || m == Wake4)
        return p - p % 4;
    if (m == Hold8 || m == Stop)
        return 0;
    return p;
}
struct Stream {
    Device &g;
    vector<Input> in;
    U seed = 0;
    Stream(Device &gpu, const string &name) : g(gpu) {
        in.reserve(frames * pixels);
        for (int p = 0; p < frames; p++) {
            auto data = surfaceFor(name, p);
            in.insert(in.end(), data.begin(), data.end());
        }
        g.start();
        g.upload(0, 0, in.data(), 2 * pixels * frames);
        vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 8 * frames, 0u);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        g.submit();
    }
    void bind(const string &key) {
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(key));
    }
    void dispatch(int p, int m) {
        if (m <= Meter) {
            g.bind(p, p + 1);
            bind(methods[m]);
            vkCmdDispatch(g.cb, m ? 32 : 64, m ? 128 : 64, 1);
            return;
        }
        bool feedback = m >= Stop;
        int start = feedback ? p : refresh(m, p);
        if (start == p) {
            bool retry = m == Retry && p > 0;
            bool probe = p == 0 || !feedback || (m == Wake4 && p == 4);
            if (probe || retry) {
                g.bind(p, (U(p) | (seed << 4)) + 1);
                bind("probe2");
                if (retry)
                    vkCmdDispatchIndirect(g.cb, g.bufs[3].id, 4ull * ((p - 1) * span + 6));
                else
                    vkCmdDispatch(g.cb, 64, 1, 1);
                g.sync();
            }
            g.bind(p, 1 + p + 8 * (probe ? 0 : retry ? 2 : 1));
            bind(feedback ? "route" : "pick2");
            vkCmdDispatch(g.cb, 1, 1, 1);
            g.barrier(g.CS, g.CS | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                          VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        }
        g.bind(p, p + 1);
        bind("direct");
        vkCmdDispatchIndirect(g.cb, g.bufs[3].id, 4ull * start * span);
        g.sync();
        bind(feedback ? "meter" : "corners");
        vkCmdDispatchIndirect(g.cb, g.bufs[3].id, 4ull * (start * span + 3));
    }
    double measure(int m, int phase, bool check) {
        if (phase < frames && phase > 0 && (m >= Stop || refresh(m, phase) != phase)) {
            g.start();
            for (int p = 0; p < phase; p++) {
                if (p)
                    g.sync();
                dispatch(p, m);
            }
            g.sync();
            g.submit();
        }
        g.start();
        if (check) {
            vkCmdFillBuffer(g.cb, g.bufs[1].id, 0, sizeof(Output) * pixels * frames, 0xffffffffu);
            vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 8 * frames, 0u);
            g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        g.beginTime();
        if (phase == frames) {
            for (int p = 0; p < frames; p++) {
                if (p)
                    g.sync();
                dispatch(p, m);
            }
        } else
            dispatch(phase, m);
        g.endTime();
        if (check)
            g.readback(1, sizeof(Output) * pixels * frames);
        g.submit();
        return g.elapsed();
    }
    void verify(const string &name);
};

void Stream::verify(const string &name) {
    vector<vector<Output>> fixed(2, vector<Output>(frames * pixels));
    for (int m = Direct; m <= Corners; m++) {
        measure(m, frames, true);
        memcpy(fixed[m].data(), g.ptr, sizeof(Output) * frames * pixels);
    }
    double rgb[frames]{}, diffuse[frames]{}, gloss[frames]{}, direct[frames]{};
    U failures[frames][4096]{}, full[frames]{}, reuse[frames]{};
    for (int p = 0; p < frames; p++) {
        auto data = in.data() + p * pixels;
        auto ref = reference(vector<Input>(data, data + pixels), 8, p);
        for (int k = 0; k < pixels; k++) {
            int x = k % W, y = k / W;
            int band = min(x % 4, 3 - x % 4) + 2 * min(y % 4, 3 - y % 4);
            bool shared = eligible(k, data, 8, true);
            reuse[p] += shared;
            if (band && !shared)
                failures[p][(y / 4) * 32 + x / 32] |= 1u << band;
            for (int m = Direct; m <= Corners; m++) {
                auto &v = fixed[m][p * pixels + k];
                test(signbit(v.tag) == (m == Corners && shared), "geometry decision");
                double s = abs(v.tag);
                test(isfinite(s) && s == fixed[0][p * pixels + k].tag, "gloss changed");
                gloss[p] = max(gloss[p], abs(s - ref[k].gloss));
                for (int ch = 0; ch < 3; ch++) {
                    double d = v.rgb[ch] - ref[k].diffuse[ch], w = 1 - .25 * ch;
                    test(isfinite(d), "nonfinite");
                    rgb[p] = max(rgb[p], abs(d - w * ref[k].gloss));
                    diffuse[p] = max(diffuse[p], abs(d - w * s));
                    if (!m)
                        direct[p] = max(direct[p], abs(d - w * s));
                }
            }
        }
        for (auto mask : failures[p])
            full[p] += __popcnt(mask);
        test(direct[p] <= 2e-7 && rgb[p] <= 5e-5 && diffuse[p] <= 3.2e-5 && gloss[p] <= 1.8e-5,
             "error budget");
    }
    for (int launch = 1; launch <= 5; launch++) {
        seed = seedOf(launch);
        U votes[frames]{};
        for (int p = 0; p < frames; p++)
            for (int r = 0; r < 64; r++) {
                U t = sample(r, p, seed);
                votes[p] += __popcnt(failures[p][(r / 8 * 16 + t / 4) * 32 + r % 8 * 4 + t % 4]);
            }
        string routed[frames], probed[frames];
        for (int m = Meter; m < Count; m++) {
            measure(m, frames, true);
            const auto *out = static_cast<const Output *>(g.ptr);
            U mode = 1, cost = 0;
            U observed[frames]{}, priced[frames]{}, fresh[frames]{};
            for (int p = 0; p < frames; p++) {
                if (m != Meter) {
                    bool probe = (!p || m == Fresh || ((m == Hold4 || m == Wake4) && p == 4) ||
                                  (m == Retry && !mode));
                    if (probe)
                        cost = 64 * votes[p];
                    else if (m >= Stop)
                        cost = mode ? full[p - 1] : 12288;
                    mode = 299 * cost < 75 * 4096;
                    priced[p] = cost;
                    fresh[p] = probe;
                    routed[p] += mode ? 'C' : 'D';
                    probed[p] += probe ? '1' : '0';
                }
                observed[p] = mode;
                test(!memcmp(out + p * pixels, &fixed[mode][p * pixels], sizeof(Output) * pixels),
                     "routed output");
            }
            // Independently replay a late isolated scope. Poison the output
            // and the entire state before replaying its prefix.
            if (launch == 1 && m >= Fresh) {
                int q = 6;
                g.start();
                vkCmdFillBuffer(g.cb, g.bufs[1].id, q * sizeof(Output) * pixels,
                                sizeof(Output) * pixels, 0xffffffffu);
                vkCmdFillBuffer(g.cb, g.bufs[5].id, 0, 8 * frames, 0xffffffffu);
                g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                g.submit();
                measure(m, q, false);
                g.start();
                g.readback(1, sizeof(Output) * pixels * (q + 1));
                g.submit();
                auto one = static_cast<const Output *>(g.ptr) + q * pixels;
                test(!memcmp(one, &fixed[observed[q]][q * pixels], sizeof(Output) * pixels),
                     "isolated output");
                // Restore the complete execution for state validation below.
                measure(m, frames, true);
            }
            if (m == Meter || m >= Stop) {
                g.start();
                g.readback(5, 8 * frames);
                g.submit();
                auto ptr = static_cast<const U *>(g.ptr);
                for (int p = 0; p < frames; p++) {
                    test(m == Meter || ptr[2 * p] == observed[p], "mode");
                    test(ptr[2 * p + 1] == full[p] * observed[p], "wave count");
                }
            }
            if (m != Meter) {
                g.start();
                g.readback(3, span * frames * 4);
                g.submit();
                auto ptr = static_cast<const U *>(g.ptr);
                for (int p = 0; p < frames; p++) {
                    auto cmd = ptr + span * (m >= Stop ? p : refresh(m, p));
                    U a = observed[p];
                    test(cmd[0] == 64 && cmd[1] == 64 && cmd[2] == 1 - a && cmd[3] == 32 &&
                             cmd[4] == 128 && cmd[5] == a,
                         "indirect shading dimensions");
                    if (m >= Stop) {
                        test(cmd[6] == 64 && cmd[7] == 1 && cmd[8] == 1 - a, "recovery command");
                        test(cmd[9] == priced[p] && cmd[10] == fresh[p], "feedback source");
                    } else
                        test(cmd[9] * 64 == priced[p], "sample");
                }
            }
        }
        for (int p = 0; p < frames; p++)
            cout << name << "," << p << "," << launch << "," << seed << "," << votes[p] << ","
                 << full[p] << "," << reuse[p] << "," << routed[p] << "," << probed[p] << ","
                 << rgb[p] << "," << diffuse[p] << "," << gloss[p] << "," << direct[p] << "\n";
    }
}

// Each phase has a descriptor view of disjoint input, output, votes and commands.
// Binding 4 is shared across phases. Each phase writes two words.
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

    vector<string> names = {"direct", "corners", "meter", "probe2", "pick2", "route"};
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(44, names, frames, stats, vector<VkDeviceSize>(frames, 0), true);
    if (stats)
        return 0;
    // Match the shared host's first discrete device.
    U count = 0;
    ok(vkEnumeratePhysicalDevices(g.ins, &count, nullptr));
    vector<VkPhysicalDevice> devices(count);
    ok(vkEnumeratePhysicalDevices(g.ins, &count, devices.data()));
    for (auto gpu : devices) {
        VkPhysicalDeviceSubgroupProperties s{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props.pNext = &s;
        vkGetPhysicalDeviceProperties2(gpu, &props);
        if (props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            test(s.subgroupSize == 32 && (s.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) &&
                     (s.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT),
                 "requires 32-wide compute subgroup votes");
            break;
        }
    }
    views(g);
    cout << setprecision(10);
    if (check)
        cout << "path,phase,launch,seed,sample,failures,reuse,routes,probes,rgb,diffuse,gloss,"
                "direct_error\n";
    else
        cout << "path,phase,round,method,total_us\n";
    int launch = check ? 0 : stoi(argv[2]);
    test(check || (launch >= 1 && launch <= 5), "launch");
    mt19937 rng(767351 + launch);
    auto order = paths;
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    for (auto &path : order) {
        Stream stream(g, path);
        if (check) {
            stream.verify(path);
            continue;
        }
        stream.seed = seedOf(launch);
        vector<int> phases = {0, 1, 2, 3, 4, 5, 6, 7, frames};
        vector<int> schedule;
        for (int m = 0; m < Count; m++)
            schedule.push_back(m);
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
