#pragma once
#include "../temporal-field/sequence.hpp"
using namespace lighting;
XY rotatePoint(XY p, U k) {
    for (U u = 0; u < (k % 4); u++)
        p = {-p.y, p.x};
    return p;
}
XY delta(XY a, XY b) { return {a.x - b.x, a.y - b.y}; }
bool equalXY(XY a, XY b) { return a.x == b.x && a.y == b.y; }
XY grid(Lamp l) { return {int(l.x * 4096), int(l.y * 4096)}; }

struct Sequence : FrameData {
    explicit Sequence(string s) : FrameData(s, 64) {
        mt19937 rng(s == "reverse" ? 47821 : 22248);
        vector<Lamp> original(L);
        for (auto &l : original) {
            l = lamp(rng);
            // A coarser grid for exact dot products in the quarter-turn test.
            if (s == "spin") {
                l.x = roundf(l.x * 256) / 256;
                l.y = roundf(l.y * 256) / 256;
            }
        }
        for (U g = 0; g < 4; g++)
            test(!equalXY(grid(original[g * 16]), grid(original[g * 16 + 1])), "ambiguous axis");
        for (U t = 0; t < F; t++) {
            int step = s == "reverse" ? -int(t) : s == "still" ? 0 : int(t);
            XY offset{768 * step, 384 * step};
            for (U k = 0; k < L; k++) {
                Lamp l = original[k];
                XY a = grid(l);
                int scale = 1;
                if ((s == "outside" || s == "coupled") && k >= 48)
                    scale = 0;
                if (s == "split" && k >= 32)
                    scale = -1;
                if (s == "spin")
                    a = rotatePoint(a, t);
                if (s == "one" && k == 19)
                    a.y += 219 * t;
                if (s == "pulse" && k == 16)
                    l.r = (t % 2) ? 0.f : 1.f;
                l.x = (a.x + scale * offset.x) / 4096.f;
                l.y = (a.y + scale * offset.y) / 4096.f;
                lights[t * L + k] = s == "chaos" ? lamp(rng) : l;
            }
            for (U i = 0; i < P; i++) {
                XY a{int(i % 256) * 32 - 4096, int(i / 256) * 32 - 4096};
                if (s == "spin")
                    a = rotatePoint(a, t);
                if (s == "drift" || s == "coupled") {
                    a.x += (i & 1 ? 2 : -2) * int(t);
                    a.y += (i & 2 ? 2 : -2) * int(t);
                }
                if (s == "cut" && t >= 4)
                    a.x = -a.x;
                if (s == "chaos")
                    a = {int(rng() % 8193) - 4096, int(rng() % 8193) - 4096};
                int scale = (s == "split" && i >= P / 2) ? -1 : 1;
                U mask = s == "mask" && (i & 255) < t * 32 ? 13 : 15;
                input[t * P + i] = {pack(a.x + scale * offset.x, a.y + scale * offset.y),
                                    detail(i, t, mask, s == "cut" && t == 4)};
            }
        }
    }
    bool exact(const string &m) const { return m != "predict" && m != "hybrid"; }
    bool identical(const string &m) const { return exact(m) && m != "loop"; }
    // Independent replay. Enumerate candidate rigid motions instead of
    // constructing a canonical axis from the first two lights like the GPU.
    int rotation(U t, U first, U size, bool quarter, bool world) const {
        U a = t * L + first, b = a - L;
        for (int rot = 0; rot < (quarter ? 4 : 1); rot++) {
            auto movement = delta(grid(lights[a]), rotatePoint(grid(lights[b]), rot));
            bool ok = !world || equalXY(movement, {0, 0});
            for (U k = 0; k < size; k++) {
                auto l = lights[a + k], prior = lights[b + k];
                ok &= l.r == prior.r && l.g == prior.g &&
                      equalXY(movement, delta(grid(l), rotatePoint(grid(prior), rot)));
            }
            if (ok)
                return rot;
        }
        return -1;
    }
    vector<U> expected(const string &m) const {
        if (m == "direct" || m == "loop")
            return vector<U>(M, 15);
        vector<U> out(M, 0);
        bool split = m == "parts" || m == "hybrid" || m == "quarter";
        U size = split ? 16 : 64;
        for (U first = 0; first < 64; first += size) {
            U bits = split ? 1u << (first / 16) : 15u;
            vector<U> last(P, 0);
            for (U t = 0; t < F; t++) {
                int rot = t ? rotation(t, first, size, m == "quarter", m == "world") : -1;
                for (U i = 0; i < P; i++) {
                    U j = t * P + i, prev = last[i] * P + i;
                    auto prior = input[prev], now = input[j];
                    bool good = rot >= 0 && !(now.material >> 31) &&
                                !(((now.material ^ prior.material) >> 24) & bits);
                    if (good) {
                        XY change;
                        if (m == "quarter") {
                            // Exact reuse is transitive. Test one step in the current orientation.
                            auto a =
                                delta(unpack(input[j - P].pos), grid(lights[(t - 1) * L + first]));
                            auto b = delta(unpack(now.pos), grid(lights[t * L + first]));
                            change = delta(b, rotatePoint(a, rot));
                        } else {
                            auto dp = delta(unpack(now.pos), unpack(prior.pos));
                            auto dl = delta(grid(lights[t * L + first]),
                                            grid(lights[last[i] * L + first]));
                            change = delta(dp, dl);
                        }
                        int64_t x = change.x, y = change.y;
                        good = x * x + y * y <= (exact(m) ? 0 : 12100);
                    }
                    if (!good) {
                        out[j] |= bits;
                        last[i] = t;
                    }
                }
            }
        }
        return out;
    }
    void dispatch(Device &g, const string &m, bool report) const {
        for (U t = 0; t < F; t++) {
            if (t)
                g.sync();
            g.bind(0, 1 + t + 256 * report);
            if (m != "loop" && m != "direct") {
                launch(g, "detect", 1);
                g.sync();
            }
            launch(g, m, P / 128);
        }
    }
};
