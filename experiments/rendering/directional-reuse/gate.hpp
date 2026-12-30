#pragma once
#include "../curved-reuse/surface.hpp"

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
