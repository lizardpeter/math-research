#include "../curved-reuse/surface.hpp"

const vector<string> scenes = {"smooth", "ripples", "rotate", "patch", "cross",
                               "steps",  "spikes",  "wipe",   "spin",  "rings"};
const vector<string> methods = {"directUnroll", "share", "tight", "rows", "cols", "local", "loose"};

bool alongRow(int k, const Input *in) {
    int base = k - k % 4 - (k / W % 4) * W;
    auto curvature = [&](int stride) {
        int cost = 0;
        for (int j : {1, 2}) {
            int a = base + j * (W + 1);
            cost += abs(int(in[a - stride].h) - 2 * int(in[a].h) + int(in[a + stride].h));
        }
        return cost;
    };
    return curvature(1) < curvature(W);
}

bool lineGate(int k, const Input *in, int position, int stride, bool tight) {
    if (position == 0 || position == 3)
        return false;
    U top = in[k].h;
    double residual = 0, moment = 0;
    for (int endpoint : {0, 3}) {
        int displacement = endpoint - position;
        U h = in[k + displacement * stride].h;
        top = max(h, top);
        double dz = (double(h) - in[k].h) / 65536.;
        if (abs(dz) > 1. / 32)
            return false;
        double weight = (3 - abs(displacement)) / 3.;
        residual += weight * dz;
        moment += weight * (dz * dz + displacement * displacement / 65536.);
    }
    double L = (tight && top <= 49152) ? .125 : .25;
    return L * (abs(residual) + .625 * moment) <= .00003;
}

void examine(const vector<Reference> &ref, const vector<Output> &full, const Output *actual,
             string method, int lights, int phase, string scene, const Input *in, const Output *rows,
             const Output *cols) {
    int horizontalPixels = 0;
    int shared = 0, active = 0;
    double maxDelta = 0, maxTotal = 0, maxDiffuse = 0, maxGloss = 0, diffGloss = 0, sum = 0;
    vector<bool> fallback(pixels / 32);
    for (int k = 0; k < pixels; ++k) {
        const auto &v = actual[k];
        bool used = signbit(v.tag);
        bool expected = false;
        int a = k % 4, b = (k / W) % 4;
        int sub = 0;
        if (method == "share" || method == "tight") {
            expected = method == "tight" ? eligible(k, in, lights, true) : ref[k].reuse;
            sub = min(a, 3 - a) + 2 * min(b, 3 - b);
        } else if (method != "directUnroll") {
            bool local = method == "local" || method == "loose";
            bool across = local ? alongRow(k, in) : method == "rows";
            horizontalPixels += across;
            int i = across ? a : b;
            sub = i == 1 || i == 2 ? i : 0;
            expected = lineGate(k, in, i, across ? 1 : W, method != "loose");
            if (method == "local") {
                const auto &fixed = across ? rows[k] : cols[k];
                test(signbit(fixed.tag) == used, "local choice changed classification");
                for (int c = 0; c < 3; c++)
                    test(abs(fixed.rgb[c] - v.rgb[c]) < 1e-6, "local choice changed color");
            }
        }
        test(used == expected, "wrong sharing decision");
        shared += used;
        if (sub && !used)
            fallback[((k / W) / 4 * (W / 32) + (k % W) / 32) * 4 + sub] = true;
        double s = abs(v.tag);
        test(isfinite(s) && s <= .250001, "invalid specular value");
        maxGloss = max(maxGloss, abs(s - ref[k].gloss));
        diffGloss = max(diffGloss, abs(s - full[k].tag));
        for (int c = 0; c < 3; c++) {
            double value = v.rgb[c], w = 1 - .25 * c;
            test(isfinite(value), "invalid color");
            maxDelta = max(maxDelta, abs(value - full[k].rgb[c]));
            double err = value - (ref[k].diffuse[c] + w * ref[k].gloss);
            maxTotal = max(maxTotal, abs(err));
            sum += err * err;
            maxDiffuse = max(maxDiffuse, abs(value - w * s - ref[k].diffuse[c]));
        }
    }
    active = int(count(fallback.begin(), fallback.end(), true));
    cout << scene << "," << lights << "," << phase << "," << method << "," << shared << ","
         << horizontalPixels << "," << active << "," << maxDelta << "," << maxTotal << "," << maxDiffuse
         << "," << maxGloss << "," << diffGloss << "," << sqrt(sum / (3 * pixels)) << "\n";
    test(maxTotal <= 5e-5 && maxDiffuse <= 3.2e-5 && maxDelta <= 3.2e-5 && maxGloss <= 1.8e-5 &&
             diffGloss <= 1.e-5,
         "empirical validation limits exceeded");
}

int main(int argc, char **argv) try {
    test(argc == 2 || argc == 3, "use check, stats or run seed");
    string mode = argv[1];
    bool check = mode == "check", stats = mode == "stats";
    test(((check || stats) && argc == 2) || (argc == 3 && mode == "run"), "bad arguments");
    vector<string> files;
    for (int n : {8})
        for (auto &m : methods)
            files.push_back(m + to_string(n));
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(6, files, 1, stats);
    if (stats)
        return 0;
    vector<tuple<string, int, int>> sweep;
    for (auto &kind : scenes)
        for (int lights : {8})
            for (int p = 0; p < 8; p++)
                sweep.emplace_back(kind, lights, p);
    mt19937 rng(check ? 0 : stoul(argv[2]));
    vector<string> order = methods;
    if (!check)
        shuffle(sweep.begin(), sweep.end(), rng);
    cout << setprecision(10);
    if (check)
        cout << "scene,lights,phase,method,shared,horizontal,groups_fallback,delta_direct,rgb_err,"
                "diffuse_err,gloss_err,gloss_delta,rms\n";
    else
        cout << "scene,lights,phase,round,method,total_us\n";
    for (auto &[scene, n, p] : sweep) {
        vector<Input> in = generate(scene, p);
        upload(g, in);
        if (check) {
            auto ref = reference(in, n, p);
            vector<Output> full(pixels), rows(pixels), cols(pixels);
            for (auto &m : methods) {
                run(g, m, n, p, true);
                if (m == "directUnroll")
                    memcpy(full.data(), g.ptr, pixels * sizeof(Output));
                if (m == "rows")
                    memcpy(rows.data(), g.ptr, pixels * sizeof(Output));
                if (m == "cols")
                    memcpy(cols.data(), g.ptr, pixels * sizeof(Output));
                examine(ref, full, static_cast<const Output *>(g.ptr), m, n, p, scene, in.data(),
                        rows.data(), cols.data());
            }
        } else {
            for (int i = -2; i < 9; ++i) {
                shuffle(order.begin(), order.end(), rng);
                for (auto &m : order) {
                    double us = run(g, m, n, p, false);
                    if (i >= 0)
                        cout << scene << "," << n << "," << p << "," << i << "," << m << "," << us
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
