#include "../../hardware/shadow-reuse/device.hpp"
#include <cmath>
#include <tuple>

constexpr int W = 1024, H = 512, pixels = W * H;
struct Input {
    U h, material;
};
struct Output {
    float rgb[3], tag;
};
using Vec = array<double, 3>;
const vector<string> scenes = {"smooth", "ripples", "steps", "spikes", "wipe"};
const vector<string> methods = {"direct", "directUnroll", "share", "shareUnroll"};

vector<Input> generate(const string &kind, int phase) {
    mt19937 rng(54321);
    vector<Input> data(pixels);
    for (int i = 0; i < pixels; ++i) {
        int a = i % W, b = i / W;
        double x = (a + .5 - 512) / 256, y = (b + .5 - 256) / 256;
        double z = .26 + .22 * sin(1.1 * x - 2.2 * y + .07 * phase);
        // A translating step and isolated outliers test different rejection patterns.
        if (kind == "ripples")
            z += .035 * cos(27 * x + 16 * y - .19 * phase);
        if (kind == "steps" || (kind == "wipe" && 7 * a < phase * W))
            z += ((a + phase) / 3 + b / 5) % 2 ? .45 : 0;
        if (kind == "spikes" && ((a + phase) % 8 == 2 && b % 8 == 5))
            z += .475;
        int h = int(floor(z * 65536 + .5));
        test(h >= 0 && h < 65536, "height out of range");
        data[i] = {U(h), U(rng()) & 0xffffffu};
    }
    return data;
}

double dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec unit(Vec a) {
    double s = 1 / sqrt(dot(a, a));
    return {a[0] * s, a[1] * s, a[2] * s};
}
double integral(Vec n, double x, double y, double z, int light) {
    double dx = (light % 4 - 1.5) - x, dy = (light < 4 ? -.625 : .625) - y;
    double d = 3.5 + .25 * (light % 4) - z, total = 0;
    Vec v[4] = {
        {dx - .5, dy - .2, d}, {dx + .5, dy - .2, d}, {dx + .5, dy + .2, d}, {dx - .5, dy + .2, d}};
    for (int j = 0; j < 4; ++j) {
        auto &a = v[j], &b = v[(j + 1) % 4];
        Vec c = {(a[1] - b[1]) * d, (b[0] - a[0]) * d, a[0] * b[1] - a[1] * b[0]};
        double len = sqrt(dot(c, c));
        // Use the actual angle between adjacent corner rays in double precision.
        total += dot(c, n) * atan2(len, dot(a, b)) / len;
    }
    return total * .5;
}
struct Reference {
    Vec diffuse;
    double gloss;
    bool reuse;
};

bool eligible(int k, const Input *in, int lights) {
    int x = k % 4, y = k / W % 4;
    if ((x == 0 || x == 3) && (y == 0 || y == 3))
        return false;
    double mean = 0, moment = 0;
    for (int i : {0, 3})
        for (int j : {0, 3}) {
            int dx = i - x, dy = j - y;
            int delta = int(in[k + dx + W * dy].h) - int(in[k].h);
            if (abs(delta) > 2048)
                return false;
            double w = (3 - abs(dx)) * (3 - abs(dy)) / 9.0;
            double dz = delta / 65536.;
            mean += w * dz;
            moment += w * (dz * dz + (dx * dx + dy * dy) / 65536.);
        }
    double L = lights == 1 ? .0625 : .25;
    return L * (abs(mean) + .625 * moment) <= .00003;
}
vector<Reference> reference(const vector<Input> &in, int lights, int phase) {
    vector<Reference> out(pixels);
    const Vec colors[] = {{1, .25, .125}, {.125, 1, .25}, {.25, .125, 1}, {.75, .875, 1}};
#pragma omp parallel for num_threads(4)
    for (int k = 0; k < pixels; ++k) {
        double x = (k % W + .5 - 512) / 256, y = (k / W + .5 - 256) / 256, z = in[k].h / 65536.;
        U m = in[k].material;
        Vec n =
            unit({((m & 255) - 127.5) * (.18 / 127.5), (((m >> 8) & 255) - 127.5) * (.18 / 127.5), 1});
        double albedo = .25 + .75 * (m >> 16) / 255;
        Vec axis = unit({.375 * (phase - 3) - x, .25 - y, 4.5 - z});
        double gloss = .25 * pow(clamp(dot(n, axis), 0., 1.), 256);
        Vec diffuse{};
        for (int i = 0; i < lights; i++) {
            double strength = albedo * integral(n, x, y, z, i);
            for (int ch = 0; ch < 3; ch++)
                diffuse[ch] += colors[i % 4][ch] * strength;
        }
        out[k] = {diffuse, gloss, eligible(k, in.data(), lights)};
    }
    return out;
}

void upload(Device &g, const vector<Input> &in) {
    g.start();
    g.upload(0, 0, in.data(), 2 * pixels);
    g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    g.submit();
}

double run(Device &g, string name, int lights, int phase, bool check) {
    bool direct = name.find("direct") == 0;
    g.start();
    if (check) {
        vkCmdFillBuffer(g.cb, g.bufs[1].id, 0, sizeof(Output) * pixels, 0xffffffffu);
        g.barrier(g.TR, g.CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    g.beginTime();
    g.bind(0, phase + 1);
    vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipelines.at(name + to_string(lights)));
    vkCmdDispatch(g.cb, direct ? W / 16 : W / 32, direct ? H / 8 : H / 4, 1);
    g.endTime();
    if (check)
        g.readback(1, sizeof(Output) * pixels);
    g.submit();
    return g.elapsed();
}

void examine(const vector<Reference> &ref, const vector<Output> &full, const Output *actual,
             string method, int lights, int phase, string scene) {
    bool adaptive = method.find("share") == 0;
    int shared = 0, active = 0;
    double maxDelta = 0, maxTotal = 0, maxDiffuse = 0, maxGloss = 0, diffGloss = 0, sum = 0;
    vector<bool> fallback(pixels / 32);
    for (int k = 0; k < pixels; ++k) {
        const auto &v = actual[k];
        bool used = signbit(v.tag);
        test(used == (adaptive && ref[k].reuse), "wrong sharing decision");
        shared += used;
        int a = k % 4, b = k / W % 4;
        int sub = min(a, 3 - a) + 2 * min(b, 3 - b);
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
    cout << scene << "," << lights << "," << phase << "," << method << "," << shared << "," << active
         << "," << maxDelta << "," << maxTotal << "," << maxDiffuse << "," << maxGloss << ","
         << diffGloss << "," << sqrt(sum / (3 * pixels)) << "\n";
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
    for (int n : {1, 8})
        for (auto &m : methods)
            files.push_back(m + to_string(n));
    if (stats)
        cout << "pipeline,executable,statistic,value\n";
    Device g(6, files, 1, stats);
    if (stats)
        return 0;
    vector<tuple<string, int, int>> sweep;
    for (auto &kind : scenes)
        for (int lights : {1, 8})
            for (int p = 0; p < 8; p++)
                sweep.emplace_back(kind, lights, p);
    mt19937 rng(check ? 0 : stoul(argv[2]));
    vector<string> order = methods;
    if (!check)
        shuffle(sweep.begin(), sweep.end(), rng);
    cout << setprecision(10);
    if (check)
        cout << "scene,lights,phase,method,shared,groups_fallback,delta_direct,rgb_err,"
                "diffuse_err,gloss_err,gloss_delta,rms\n";
    else
        cout << "scene,lights,phase,round,method,total_us\n";
    for (auto &[scene, n, p] : sweep) {
        vector<Input> in = generate(scene, p);
        upload(g, in);
        if (check) {
            auto ref = reference(in, n, p);
            vector<Output> full(pixels);
            for (auto &m : methods) {
                run(g, m, n, p, true);
                if (m == "direct")
                    memcpy(full.data(), g.ptr, pixels * sizeof(Output));
                examine(ref, full, static_cast<const Output *>(g.ptr), m, n, p, scene);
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
