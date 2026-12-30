#include "stream.hpp"

struct Kernel {
    string name;
    U width, copies, old;
};
struct Job {
    string tag;
    U length;
    vector<Kernel> group;
};
const vector<string> held{"repeat", "groups", "all", "wide"};

double submit(Device &g, const Receivers &data, const Job &plan, bool verify) {
    // A check also exercises a nonzero dispatch base. Prefix outputs must
    // retain their sentinel value when using the suffix of the input.
    U first = verify ? maxBatches - plan.length : 0;
    U pos = first;
    g.start();
    g.bind();
    if (verify) {
        vkCmdFillBuffer(g.cb, g.bufs[3].id, 0, g.bytes * maxBatches, 0xccccccccu);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    g.beginTime();
    for (const Kernel &k : plan.group) {
        if (k.old)
            g.dispatch(k.name, pos);
        else {
            vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(k.name));
            vkCmdDispatchBase(g.cb, 0, pos, 0, (N / 128) * k.copies, 1, 1);
        }
        pos += k.width;
    }
    g.endTime();
    g.readback(3, pos * g.bytes);
    g.submit();
    auto got = static_cast<const U *>(g.ptr);
    if (first)
        test(all_of(got, got + first * N, [](U x) { return x == 0xccccccccu; }),
             "overwrote prefix");
    if (memcmp(got + first * N, data.truth.data() + first * N, plan.length * g.bytes))
        throw runtime_error("wrong count in " + plan.tag + " for " + to_string(plan.length));
    return g.elapsed();
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "stats, check, train or held");
    string mode = argv[1];
    U launch = argc == 3 ? stoul(argv[2]) : 0;
    bool stats = mode == "stats", check = mode == "check", train = mode == "train";
    test(((stats || check) && argc == 2) ||
             ((train || mode == "held") && launch >= 1 && launch <= 5),
         "mode");
    map<string, Kernel> menu;
    vector<string> entries;
    vector<Job> jobs;
    ifstream kernels("kernels.txt");
    Kernel k;
    while (kernels >> k.name >> k.width >> k.copies >> k.old) {
        test(k.width >= 1 && k.width <= maxBatches && k.copies >= 1 && k.copies <= k.width &&
                 k.width % k.copies == 0,
             "width");
        test(menu.emplace(k.name, k).second, "duplicate kernel");
        entries.push_back(k.name);
        jobs.push_back({k.name, k.width, {k}});
    }
    test(kernels.eof() && !menu.empty(), "kernel list");
    if (mode == "held") {
        jobs.clear();
        ifstream schedule("schedule.txt");
        U length, count;
        string name;
        while (schedule >> name >> length >> count) {
            test(length <= maxBatches && count >= 1 && count <= length, "partition");
            Job j{name, length, {}};
            U total = 0;
            for (U i = 0; i < count; i++) {
                string op;
                test(bool(schedule >> op), "missing pipeline");
                j.group.push_back(menu.at(op));
                total += menu.at(op).width;
            }
            test(total == length, "schedule sum");
            jobs.push_back(j);
        }
        test(schedule.eof() && !jobs.empty(), "schedule list");
    }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(maxBatches, entries, 1, stats);
    if (stats)
        return 0;
    if (check)
        cout << "scene,seed,first_sum,sum,changes,kernels,answers\n";
    else
        cout << "scene,round,method,batches,us\n";
    mt19937 rng(88573 + launch);
    auto order = paths;
    shuffle(order.begin(), order.end(), rng);
    for (auto p : order) {
        bool calibration = p.name == "half";
        bool testCase = find(held.begin(), held.end(), p.name) != held.end();
        if (check ? !(calibration || testCase) : !(train ? calibration : testCase))
            continue;
        Receivers data(p, false);
        data.upload(g);
        for (int t = 0; t < (check ? 1 : 32); t++) {
            g.start();
            g.bind();
            for (int x = 0; x < 32; x++) {
                g.dispatch("direct");
                g.sync();
            }
            g.submit();
        }
        if (check) {
            uint64_t answers = 0;
            for (auto &plan : jobs) {
                submit(g, data, plan, true);
                answers += uint64_t(plan.length) * N;
            }
            cout << p.name << "," << p.seed << ","
                 << accumulate(data.expected.begin(), data.expected.end(), 0ull) << "," << data.sum
                 << "," << data.changes << "," << jobs.size() << "," << answers << "\n";
        } else {
            for (int r = -2; r < (train ? 7 : 5); r++) {
                shuffle(jobs.begin(), jobs.end(), rng);
                for (auto &plan : jobs) {
                    double us = submit(g, data, plan, false);
                    if (r >= 0)
                        cout << p.name << "," << r << "," << plan.tag << "," << plan.length << ","
                             << setprecision(10) << us << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
