#include "../../rendering/curved-reuse/surface.hpp"

// The first four inputs are for tuning, the rest for validation.
const vector<pair<string, int>> scenes = {{"smooth", 0}, {"smooth", 4}, {"ripples", 1}, {"steps", 3},
                                          {"patch", 7},  {"spin", 2},   {"rings", 3},   {"cross", 7},
                                          {"spikes", 5}, {"wipe", 6}};

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "use check, stats or run seed");
    string task = argv[1];
    bool check = task == "check", stats = task == "stats";
    test((argc == 2 && (check || stats)) || (argc == 3 && task == "run"), "invalid mode");
    ifstream manifest("manifest.txt");
    string file;
    vector<string> methods, files;
    while (manifest >> file) {
        test(file.find("direct") == 0, "expected full-frame kernel");
        methods.push_back(file);
        files.push_back(file + "8");
    }
    test(methods.size() >= 2 && methods[0] == "directUnroll" && methods[1] == "directLoop",
         "invalid manifest");
    if (check) {
        for (int f = 0; f < 3; f++)
            for (int u = 0; u < 2; u++)
                files.push_back("directAudit" + to_string(f) + to_string(u) + "8");
    }
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(6, files, 1, stats);
    if (stats)
        return 0;
    auto order = scenes;
    mt19937 rng(check ? 0 : stoul(argv[2]));
    if (!check)
        shuffle(order.begin(), order.end(), rng);
    cout << setprecision(10);
    if (check)
        cout << "scene,phase,method,peak_rgb,peak_diffuse,rms_diffuse,delta_gpu,delta_gloss,min_z,max_"
                "z\n";
    else
        cout << "scene,phase,round,method,us\n";
    for (auto [s, p] : order) {
        auto in = generate(s, p);
        upload(g, in);
        if (check) {
            auto ref = reference(in, 8, p);
            vector<Output> base(pixels);
            float zmin = 1, zmax = 0;
            for (int f = 0; f < 3; f++)
                for (int u = 0; u < 2; u++) {
                    run(g, "directAudit" + to_string(f) + to_string(u), 8, p, true);
                    auto out = static_cast<const Output *>(g.ptr);
                    for (int k = 0; k < pixels; k++) {
                        float lo = out[k].rgb[0], hi = out[k].rgb[1];
                        test(lo >= 0 && hi <= .081 && lo <= hi, "out-of-range cosine");
                        zmin = min(zmin, lo);
                        zmax = max(zmax, hi);
                    }
                }
            for (auto &m : methods) {
                run(g, m, 8, p, true);
                if (m == "directUnroll")
                    memcpy(base.data(), g.ptr, sizeof(Output) * pixels);
                auto out = static_cast<const Output *>(g.ptr);
                double peak = 0, diffuse = 0, sum = 0, delta = 0, gloss = 0;
                for (int k = 0; k < pixels; k++) {
                    double s0 = out[k].tag;
                    test(isfinite(s0) && s0 >= 0 && s0 <= .250001, "invalid highlight");
                    gloss = max(gloss, abs(s0 - base[k].tag));
                    for (int c = 0; c < 3; c++) {
                        double w = 1 - .25 * c, v = out[k].rgb[c];
                        test(isfinite(v), "nonfinite pixel");
                        double e = v - ref[k].diffuse[c];
                        peak = max(peak, abs(e - w * ref[k].gloss));
                        diffuse = max(diffuse, abs(e - w * s0));
                        sum += (e - w * s0) * (e - w * s0);
                        delta = max(delta, abs(v - base[k].rgb[c]));
                    }
                }
                test(peak < .001 && gloss < 1e-5, "gross rendering error");
                cout << s << "," << p << "," << m << "," << peak << "," << diffuse << ","
                     << sqrt(sum / (3 * pixels)) << "," << delta << "," << gloss << "," << zmin << ","
                     << zmax << "\n";
            }
        } else {
            for (int r = -2; r < 9; r++) {
                shuffle(methods.begin(), methods.end(), rng);
                for (auto &m : methods) {
                    double t = run(g, m, 8, p, false);
                    if (r >= 0)
                        cout << s << "," << p << "," << r << "," << m << "," << t << "\n";
                }
            }
        }
    }
    return 0;
} catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
}
