#include "sequence.hpp"
using namespace lighting;
const vector<string> scenes{"still", "slow",   "repeat", "thin", "limit", "fast",
                            "group", "spread", "edit",   "mask", "cut"};
const vector<string> methods{"loop", "direct", "hold", "tangent", "packed"};

struct Sequence : FrameData {
    bool edit(U t) const { return name == "edit" && t > 0 && (t % 3) == 0; }
    explicit Sequence(string s) : FrameData(s, s == "thin" ? 8 : 64) {
        mt19937 gen(s == "repeat" ? 3127 : 81919);
        for (U t = 0; t < F; t++) {
            for (U k = 0; k < L; k++) {
                lights[t * L + k] =
                    (!t || (edit(t) && k == 0)) ? lamp(gen) : lights[(t - 1) * L + k];
            }
            for (U i = 0; i < P; i++) {
                int step = s == "still" ? 0 : s == "fast" ? 128 : s == "limit" ? 55 : 2;
                U j = t * P + i;
                bool jumped = t && ((s == "group" && (i / 128) % 8 == t % 8) ||
                                    (s == "spread" && i % 8 == t % 8) || (s == "cut" && t == 4));
                int x = int(i % 256) * 32 - 4096, y = int(i / 256) * 32 - 4096;
                if (t) {
                    auto p = unpack(input[j - P].pos);
                    x = p.x + (i & 1 ? step : -step);
                    y = p.y + (i & 2 ? step : -step);
                }
                if (jumped) {
                    x = int(gen() % 8193) - 4096;
                    y = int(gen() % 8193) - 4096;
                }
                U mask = 15;
                if (s == "mask" && (i & 255) < 32 * t)
                    mask = 13;
                input[j] = {pack(x, y), detail(i, t, mask, jumped)};
            }
        }
    }
    bool exact(const string &m) const { return m == "loop" || m == "direct"; }
    bool identical(const string &m) const { return m == "direct"; }
    vector<U> expected(const string &m) const {
        vector<U> out(M, 15);
        if (exact(m))
            return out;
        for (U i = 0; i < P; i++) {
            U last = i;
            for (U t = 1; t < F; t++) {
                U j = t * P + i;
                auto a = unpack(input[last].pos), b = unpack(input[j].pos);
                int64_t dx = b.x - a.x, dy = b.y - a.y;
                bool valid = !edit(t) && !(input[j].material >> 31) &&
                             !((input[j].material ^ input[last].material) & 0x0f000000u);
                if (valid && dx * dx + dy * dy <= (m == "hold" ? 9 : 12100))
                    out[j] = 0;
                else
                    last = j;
            }
        }
        return out;
    }
    void dispatch(Device &g, const string &m, bool report) const {
        string kernel = m + to_string(L);
        for (U t = 0; t < F; t++) {
            if (t)
                g.sync();
            g.bind(0, 1 + t + 16 * edit(t) + 256 * report);
            launch(g, kernel, P / 128);
        }
    }
};
int main(int argc, char **argv) {
    vector<string> kernels;
    for (auto m : methods)
        for (auto n : {8, 64})
            kernels.push_back(m + to_string(n));
    return run<Sequence>(argc, argv, scenes, methods, kernels);
}
