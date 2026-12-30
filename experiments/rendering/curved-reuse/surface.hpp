#pragma once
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
// The extra orientations are used by the directional study.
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
        if (kind == "rotate" || kind == "patch" || kind == "cross") {
            bool swap = (phase >= 4);
            if (kind == "patch")
                swap ^= (((a + phase * 13) / 96 + b / 64) % 2 == 1);
            double u = swap ? y : x, v = swap ? x : y;
            z += .035 * cos(27 * u + 16 * v - .19 * phase);
            if (kind == "cross")
                z += .032 * cos(36 * v - 11 * u + .31 * phase) + .04;
        }
        if (kind == "spin") {
            double theta = phase * 1.5707963267948966 / 7;
            z += .036 * cos(31 * (cos(theta) * x + sin(theta) * y) - .22 * phase);
        }
        if (kind == "rings") {
            double dx = x + .42 - .12 * phase, dy = y - .15;
            z += .033 * cos(30 * sqrt(dx * dx + dy * dy) + .35 * phase);
        }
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

bool eligible(int k, const Input *in, int lights, bool tight = false) {
    int x = k % 4, y = k / W % 4;
    if ((x == 0 || x == 3) && (y == 0 || y == 3))
        return false;
    U top = in[k].h;
    double mean = 0, moment = 0;
    for (int i : {0, 3})
        for (int j : {0, 3}) {
            int dx = i - x, dy = j - y;
            top = max(top, in[k + dx + W * dy].h);
            int delta = int(in[k + dx + W * dy].h) - int(in[k].h);
            if (abs(delta) > 2048)
                return false;
            double w = (3 - abs(dx)) * (3 - abs(dy)) / 9.0;
            double dz = delta / 65536.;
            mean += w * dz;
            moment += w * (dz * dz + (dx * dx + dy * dy) / 65536.);
        }
    double L = lights == 1 ? .0625 : (tight && top <= 49152 ? .125 : .25);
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
