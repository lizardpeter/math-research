#include "stream.hpp"

const vector<string> entries = {"updateMap",  "rebuild",   "repair", "updateBoth",
                                "fuseDirect", "fuseProof", "direct", "proof"};
const vector<string> tests = {"direct", "fuseDirect", "rebuild", "repair", "updateBoth", "fuseProof"};
const vector<U> percentages = {0, 1, 5, 25, 50, 100};

void frame(Device &g, const string &m, U b) {
    if (m == "fuseDirect" || m == "fuseProof") {
        g.dispatch(m, b);
        return;
    }
    g.dispatch(m == "updateBoth" ? "updateBoth" : "updateMap", b);
    g.sync();
    if (m == "rebuild" || m == "repair") {
        g.dispatch(m, b);
        g.sync();
    }
    g.dispatch(m == "direct" ? "direct" : "proof", b);
}

double run(Stream &s, Device &g, const string &m, bool warm, bool verify) {
    if (verify) {
        g.start();
        for (U i : {2, 3, 5})
            vkCmdFillBuffer(g.cb, g.bufs[i].id, 0, VK_WHOLE_SIZE, 0xcdcdcdcdu);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        g.submit();
    }
    if (warm) {
        // Finish initialization in another submission so a top-of-pipe
        // timestamp cannot accidentally include the first dispatch.
        g.start();
        g.bind();
        frame(g, m, 0);
        g.sync();
        g.submit();
    }
    g.start();
    g.bind();
    g.beginTime();
    U first = warm ? 1 : 0;
    for (U b = first; b < batches; ++b) {
        if (b != first)
            g.sync();
        frame(g, m, b);
    }
    g.endTime();
    if (verify)
        g.readback(3, g.bytes * batches);
    g.submit();
    double usec = g.elapsed();
    if (verify) {
        if (memcmp(g.ptr, s.truth.data(), g.bytes * batches))
            throw runtime_error("Query mismatch " + m);
        s.checkFinal(g, m != "direct" && m != "fuseDirect");
    }
    return usec;
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "Use check, stats or run <seed>");
    string mode = argv[1];
    bool zoom = mode == "limits" || mode == "limitsCheck";
    bool verify = mode == "check" || mode == "limitsCheck", stats = mode == "stats";
    test((argc == 2 && (verify || stats)) || (argc == 3 && (mode == "run" || mode == "limits")),
         "Invalid mode");
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(11, entries, 1, stats);
    if (stats)
        return 0;
    if (verify)
        cout << "scene,layout,percent,batch,added,removed,unresolved,groups_with_unresolved,groups_with_"
                "updates\n";
    else
        cout << setprecision(10) << "scene,layout,percent,round,scope,method,total_us\n";
    mt19937 rng(verify ? 0 : stoul(argv[2]));
    vector<pair<bool, U>> sweeps;
    const vector<U> fine = {50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100};
    for (auto p : (zoom ? fine : percentages))
        for (bool scatter : {false, true})
            sweeps.push_back({scatter, p});
    vector<pair<string, bool>> runs;
    const vector<string> finalist = {"fuseDirect", "fuseProof"};
    for (auto m : (zoom ? finalist : tests))
        for (bool warm : {false, true})
            runs.push_back({m, warm});
    bool reverse = !verify && (rng() & 1);
    for (bool rough : {reverse, !reverse}) {
        if (rough && zoom)
            continue;
        Stream s(rough);
        if (!verify)
            shuffle(sweeps.begin(), sweeps.end(), rng);
        for (auto [scatter, p] : sweeps) {
            s.prepare(g, scatter, p, verify);
            for (int r = verify ? 0 : -2; r < (verify ? 1 : 7); ++r) {
                if (!verify)
                    shuffle(runs.begin(), runs.end(), rng);
                for (auto &[m, warm] : runs) {
                    double t = run(s, g, m, warm, verify);
                    if (!verify && r >= 0)
                        cout << (rough ? "rough" : "ramp") << "," << (scatter ? "scattered" : "bands")
                             << "," << p << "," << r << "," << (warm ? "steady" : "cold") << "," << m
                             << "," << t << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
